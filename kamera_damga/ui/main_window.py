"""Ana pencere: video kuyruğu, bölge seçimi, stil ayarları ve canlı önizleme."""

from __future__ import annotations

import datetime
import os
import subprocess
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QDateTime, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDateTimeEdit,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout,
    QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QToolButton,
    QVBoxLayout, QWidget,
)

from ..core import cleanplate, profiles as profile_store, stamp
from ..core.filename import fallback_start_time, guess_start_time
from ..core.geometry import Rect
from ..core.profiles import TEXT_MODES, CameraProfile
from ..core.renderer import PRESETS, FrameComposer, RenderJob, default_output_path
from ..core.video import VideoError, VideoInfo, VideoSource, ffmpeg_path, probe_video
from .frame_view import FrameView, Overlay
from .worker import RenderWorker

VIDEO_EXTS = {
    ".avi", ".mp4", ".ts", ".mkv", ".mov", ".mpg", ".mpeg",
    ".dav", ".264", ".h264", ".wmv", ".flv",
}
VIDEO_FILTER = (
    "Video dosyaları (*.avi *.mp4 *.ts *.mkv *.mov *.mpg *.mpeg *.dav *.264 *.h264 *.wmv *.flv);;"
    "Tüm dosyalar (*.*)"
)

ERASE_KEY = "erase"
TEXT_KEY = "text"
ERASE_COLOR = QColor(255, 96, 96)
TEXT_COLOR = QColor(80, 190, 255)

STATUS_WAITING = "Bekliyor"
STATUS_DONE = "Tamamlandı"
STATUS_ERROR = "Hata"
STATUS_CANCELLED = "İptal"
STATUS_QUEUED = "Sırada"
STATUS_RUNNING = "İşleniyor"

STEPS = (
    ("1", "Video ekle"),
    ("2", "Saati seç"),
    ("3", "Alanı işaretle"),
    ("4", "İşle"),
)


@dataclass
class QueueItem:
    path: str
    info: VideoInfo
    profile: CameraProfile
    start_time: datetime.datetime
    status: str = STATUS_WAITING
    output_path: str = ""
    warnings: list[str] = field(default_factory=list)


class ColorButton(QPushButton):
    """Seçili rengi gösteren ve tıklanınca renk seçici açan buton."""

    colorChanged = Signal(str)

    def __init__(self, color: str = "#FFFFFF", parent=None):
        super().__init__(parent)
        self._color = color
        self.setFixedWidth(72)
        self.clicked.connect(self._pick)
        self._refresh()

    def color(self) -> str:
        return self._color

    def set_color(self, value: str) -> None:
        self._color = value or "#FFFFFF"
        self._refresh()

    def _refresh(self) -> None:
        pixmap = QPixmap(40, 14)
        pixmap.fill(QColor(self._color))
        self.setIcon(pixmap)
        self.setText(self._color.upper())

    def _pick(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._color), self, "Renk seç")
        if chosen.isValid():
            self.set_color(chosen.name())
            self.colorChanged.emit(self._color)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kamera Damga")
        self.resize(1540, 960)
        self.setAcceptDrops(True)

        self.settings = QSettings("KameraDamga", "KameraDamga")
        self.items: list[QueueItem] = []
        self.worker: RenderWorker | None = None
        self._source: VideoSource | None = None
        self._source_path = ""
        self._loading = False
        self._frame_index = 0
        self._raw_frame: np.ndarray | None = None
        self._composed_frame: np.ndarray | None = None
        self._show_original = False
        self._zoom_override = False
        self._last_outputs: list[str] = []

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._rebuild_preview)

        self._build_ui()
        self._reload_profile_list()
        self._sync_method_widgets()
        self._sync_text_mode_widgets()
        self._set_editors_enabled(False)
        self._check_ffmpeg()
        self._update_steps()
        self._apply_stylesheet()

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_queue_panel())
        splitter.addWidget(self._build_preview_panel())
        splitter.addWidget(self._build_settings_panel())
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([320, 820, 380])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 8)
        layout.setSpacing(8)
        layout.addWidget(self._build_step_bar())
        layout.addWidget(splitter, 1)
        layout.addWidget(self._build_action_bar())
        self.setCentralWidget(central)
        self.statusBar().showMessage("Hazır — video eklemek için sürükleyin veya Ctrl+O")

        QShortcut(QKeySequence("Ctrl+O"), self, self._add_videos)
        QShortcut(QKeySequence("Ctrl+S"), self, self._save_profile)
        QShortcut(QKeySequence("F5"), self, self._request_preview)
        QShortcut(QKeySequence(Qt.Key_Space), self, self._toggle_compare)
        QShortcut(QKeySequence("Ctrl+1"), self, self._zoom_to_roi)

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet("""
            QGroupBox {
                font-weight: 600;
                margin-top: 10px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            QPushButton {
                padding: 5px 10px;
            }
            QPushButton#primaryButton {
                background: #2f6fed;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: 600;
                padding: 7px 16px;
            }
            QPushButton#primaryButton:disabled {
                background: #8aa7e0;
            }
            QPushButton#primaryButton:hover:!disabled {
                background: #2558c7;
            }
            QFrame#stepBar {
                background: #f3f5f8;
                border: 1px solid #d7dde7;
                border-radius: 6px;
            }
            QLabel#stepActive {
                color: #1f4fb8;
                font-weight: 700;
            }
            QLabel#stepDone {
                color: #2f7d32;
                font-weight: 600;
            }
            QLabel#stepIdle {
                color: #7a8290;
            }
        """)

    def _build_step_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("stepBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(0)

        self._step_labels: list[QLabel] = []
        for index, (num, title) in enumerate(STEPS):
            label = QLabel(f"{num}. {title}")
            label.setObjectName("stepIdle")
            label.setAlignment(Qt.AlignCenter)
            self._step_labels.append(label)
            layout.addWidget(label, 1)
            if index < len(STEPS) - 1:
                arrow = QLabel("→")
                arrow.setAlignment(Qt.AlignCenter)
                arrow.setStyleSheet("color: #a0a8b4; padding: 0 6px;")
                layout.addWidget(arrow)
        return bar

    def _build_queue_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        layout.addWidget(QLabel("<b>İşlem kuyruğu</b>"))

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Dosya", "Profil", "Başlangıç", "Durum"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.currentCellChanged.connect(lambda row, *_: self._select_item(row))
        self.table.cellDoubleClicked.connect(self._on_table_double_click)
        layout.addWidget(self.table, 3)

        buttons = QHBoxLayout()
        self.btn_add = QPushButton("Video ekle…")
        self.btn_add.clicked.connect(self._add_videos)
        self.btn_remove = QPushButton("Kaldır")
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_clear = QPushButton("Temizle")
        self.btn_clear.clicked.connect(self._clear_queue)
        for button in (self.btn_add, self.btn_remove, self.btn_clear):
            buttons.addWidget(button)
        layout.addLayout(buttons)

        self.btn_apply_all = QPushButton("Ayarları tüm videolara uygula")
        self.btn_apply_all.clicked.connect(self._apply_to_all)
        layout.addWidget(self.btn_apply_all)

        out_row = QHBoxLayout()
        self.btn_open_output = QPushButton("Çıktıyı aç")
        self.btn_open_output.setEnabled(False)
        self.btn_open_output.clicked.connect(self._open_selected_output)
        self.btn_open_folder = QPushButton("Klasörde göster")
        self.btn_open_folder.setEnabled(False)
        self.btn_open_folder.clicked.connect(self._reveal_selected_output)
        out_row.addWidget(self.btn_open_output)
        out_row.addWidget(self.btn_open_folder)
        layout.addLayout(out_row)

        self.btn_toggle_log = QToolButton()
        self.btn_toggle_log.setText("▾ Günlük")
        self.btn_toggle_log.setCheckable(True)
        self.btn_toggle_log.setChecked(False)
        self.btn_toggle_log.toggled.connect(self._toggle_log)
        layout.addWidget(self.btn_toggle_log)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMaximumHeight(140)
        self.log.setVisible(False)
        layout.addWidget(self.log)
        return panel

    def _build_preview_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Düzenlenen alan:"))
        self.combo_overlay = QComboBox()
        self.combo_overlay.addItem("Silinecek alan", ERASE_KEY)
        self.combo_overlay.addItem("Yazı konumu", TEXT_KEY)
        self.combo_overlay.currentIndexChanged.connect(
            lambda: self.view.set_active_overlay(self.combo_overlay.currentData())
        )
        toolbar.addWidget(self.combo_overlay)
        toolbar.addSpacing(8)

        toolbar.addWidget(QLabel("Yakınlaştırma:"))
        self.combo_zoom = QComboBox()
        for label, value in [("Sığdır", 0.0), ("50%", 0.5), ("100%", 1.0), ("200%", 2.0), ("400%", 4.0)]:
            self.combo_zoom.addItem(label, value)
        self.combo_zoom.setCurrentIndex(0)  # varsayılan: sığdır
        self.combo_zoom.currentIndexChanged.connect(self._apply_zoom)
        toolbar.addWidget(self.combo_zoom)

        self.btn_zoom_roi = QPushButton("Alana zoom")
        self.btn_zoom_roi.setToolTip("Seçili damga alanına yakınlaştır (Ctrl+1)")
        self.btn_zoom_roi.clicked.connect(self._zoom_to_roi)
        toolbar.addWidget(self.btn_zoom_roi)

        self.chk_compare = QCheckBox("Orijinal")
        self.chk_compare.setToolTip("İşlenmiş / orijinal karşılaştır (Space)")
        self.chk_compare.toggled.connect(self._on_compare_toggled)
        toolbar.addWidget(self.chk_compare)
        toolbar.addStretch(1)

        self.btn_refresh = QPushButton("Yenile (F5)")
        self.btn_refresh.clicked.connect(self._request_preview)
        toolbar.addWidget(self.btn_refresh)
        layout.addLayout(toolbar)

        self.view = FrameView()
        self.view.set_empty_message(
            "Video ekleyin",
            "Dosyaları buraya sürükleyin veya Ctrl+O ile seçin",
        )
        self.view.add_overlay(Overlay(ERASE_KEY, "Silinecek alan", ERASE_COLOR, Rect(), True))
        self.view.add_overlay(Overlay(TEXT_KEY, "Yazı", TEXT_COLOR, Rect(), False))
        self.view.rectChanged.connect(self._on_rect_changed)
        self.view.rectCommitted.connect(self._on_rect_committed)
        self.view.cursorMoved.connect(
            lambda x, y: self.statusBar().showMessage(f"İmleç: {x}, {y}")
        )

        self.scroll = QScrollArea()
        self.scroll.setWidget(self.view)
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.scroll, 1)

        timeline = QHBoxLayout()
        timeline.addWidget(QLabel("Kare:"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._on_slider)
        timeline.addWidget(self.slider, 1)
        self.lbl_frame = QLabel("-")
        self.lbl_frame.setMinimumWidth(210)
        timeline.addWidget(self.lbl_frame)
        layout.addLayout(timeline)

        self.lbl_info = QLabel("Video seçilmedi — dosyaları sürükleyip bırakabilirsiniz")
        self.lbl_info.setStyleSheet("color: #888;")
        self.lbl_info.setWordWrap(True)
        layout.addWidget(self.lbl_info)
        return panel

    def _build_settings_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(8)

        # Öncelik sırası: saat → profil → görünüm → silme → çıktı → gelişmiş
        layout.addWidget(self._group_time())
        layout.addWidget(self._group_profile())
        layout.addWidget(self._group_text())
        layout.addWidget(self._group_erase())
        layout.addWidget(self._group_output())
        layout.addWidget(self._group_advanced())
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(container)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        return scroll

    @staticmethod
    def _help(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("color: #6b7280; font-size: 11px;")
        return label

    def _group_time(self) -> QGroupBox:
        box = QGroupBox("1. Gösterilecek tarih ve saat")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        layout.addWidget(self._help(
            "Videonun ilk karesinde yazılacak zamandır. Sonraki karelerde saat "
            "videoyla birlikte ilerler. Dosya adından otomatik okunur; yanlışsa düzeltin."
        ))

        self.edit_time = QDateTimeEdit()
        self.edit_time.setDisplayFormat("dd.MM.yyyy  HH:mm:ss")
        self.edit_time.setCalendarPopup(True)
        self.edit_time.setMinimumHeight(36)
        font = self.edit_time.font()
        font.setPointSize(12)
        font.setBold(True)
        self.edit_time.setFont(font)
        self.edit_time.dateTimeChanged.connect(self._on_time_changed)
        layout.addWidget(self.edit_time)

        self.lbl_time_preview = QLabel("Videoda görünecek: —")
        self.lbl_time_preview.setStyleSheet(
            "background:#111827; color:#f9fafb; padding:8px 10px; "
            "border-radius:4px; font-family: Consolas, monospace; font-size: 13px;"
        )
        self.lbl_time_preview.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.lbl_time_preview)

        row = QHBoxLayout()
        btn_file = QPushButton("Dosya adından al")
        btn_file.setToolTip("Dosya adındaki 20260723100000 gibi tarihi buraya yazar.")
        btn_file.clicked.connect(self._time_from_filename)
        row.addWidget(btn_file)
        btn_now = QPushButton("Şimdi")
        btn_now.setToolTip("Bilgisayarın şu anki saatini yazar.")
        btn_now.clicked.connect(self._time_now)
        row.addWidget(btn_now)
        layout.addLayout(row)
        return box

    def _group_profile(self) -> QGroupBox:
        box = QGroupBox("2. Kamera profili")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        layout.addWidget(self._help(
            "Her kamera için alan konumu, yazı stili ve silme yöntemi bir kez ayarlanır, "
            "profil olarak kaydedilir. Aynı kameranın sonraki videolarında listeden seçmeniz yeter."
        ))

        self.lbl_active_profile = QLabel("Aktif profil: (yok)")
        self.lbl_active_profile.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.lbl_active_profile)

        self.combo_profile = QComboBox()
        self.combo_profile.setMinimumHeight(30)
        self.combo_profile.setToolTip("Kayıtlı kamera profilleri. Seçince ayarlar otomatik yüklenir.")
        self.combo_profile.activated.connect(self._on_profile_chosen)
        layout.addWidget(self.combo_profile)

        row = QHBoxLayout()
        self.btn_save_profile = QPushButton("Profili kaydet")
        self.btn_save_profile.setObjectName("primaryButton")
        self.btn_save_profile.setToolTip(
            "Şu anki alan, stil ve silme ayarlarını bir kamera adına kaydeder (Ctrl+S)."
        )
        self.btn_save_profile.clicked.connect(self._save_profile)
        row.addWidget(self.btn_save_profile, 2)

        btn_reload = QPushButton("Yeniden yükle")
        btn_reload.setToolTip("Listeden seçili profili tekrar uygular (yaptığınız değişiklikleri geri alır).")
        btn_reload.clicked.connect(self._load_profile)
        row.addWidget(btn_reload, 1)

        btn_delete = QPushButton("Sil")
        btn_delete.setToolTip("Seçili profili diskten siler.")
        btn_delete.clicked.connect(self._delete_profile)
        row.addWidget(btn_delete)
        layout.addLayout(row)
        return box

    def _group_erase(self) -> QGroupBox:
        box = QGroupBox("4. Eski damgayı temizle")
        layout = QFormLayout(box)

        layout.addRow(self._help(
            "Önizlemede fareyle eski tarihin üzerine kutu çizin. "
            "Aşağıdaki yöntem o kutunun içini nasıl dolduracağını seçer."
        ))

        self.combo_method = QComboBox()
        for key, label in cleanplate.METHODS.items():
            self.combo_method.addItem(label, key)
        self.combo_method.setToolTip("Eski yazının olduğu alanı temizleme biçimi.")
        self.combo_method.currentIndexChanged.connect(self._on_method_changed)
        layout.addRow("Temizleme:", self.combo_method)

        self.lbl_method_hint = QLabel()
        self.lbl_method_hint.setWordWrap(True)
        self.lbl_method_hint.setStyleSheet("color: #6b7280; font-size: 11px;")
        layout.addRow(self.lbl_method_hint)
        return box

    def _group_text(self) -> QGroupBox:
        box = QGroupBox("3. Yazı görünümü")
        layout = QFormLayout(box)

        layout.addRow(self._help(
            "Yeni tarihin nasıl görüneceği. Kamera damgasına yakın durması için "
            "üstten bir DVR stil seçin; gerekirse boyut ve rengi ince ayarlayın."
        ))

        self.combo_style_preset = QComboBox()
        self.combo_style_preset.addItem("— hazır stil seç —", None)
        for label, fields in stamp.STYLE_PRESETS:
            self.combo_style_preset.addItem(label, fields)
        self.combo_style_preset.setToolTip(
            "Hazır görünüm. DVR OSD beyaz/kırmızı çoğu kamerada en doğru seçimdir."
        )
        self.combo_style_preset.currentIndexChanged.connect(self._on_style_preset)
        layout.addRow("Hazır stil:", self.combo_style_preset)

        self.combo_font = QComboBox()
        self._font_show_all = False
        self._reload_font_combo()
        self.combo_font.setToolTip("Yazı tipi. Varsayılan: DVR OSD (piksel).")
        self.combo_font.currentIndexChanged.connect(self._on_setting_changed)
        layout.addRow("Font:", self.combo_font)

        self.chk_all_fonts = QCheckBox("Tüm sistem fontlarını listele")
        self.chk_all_fonts.setToolTip("Gerekmedikçe açmayın — liste çok uzar.")
        self.chk_all_fonts.toggled.connect(self._on_toggle_all_fonts)
        layout.addRow(self.chk_all_fonts)

        self.spin_size = QSpinBox()
        self.spin_size.setRange(6, 400)
        self.spin_size.setToolTip("Yazı yüksekliği. OSD için genelde 16–22 yeter.")
        self.spin_size.valueChanged.connect(self._on_setting_changed)
        layout.addRow("Boyut:", self.spin_size)

        self.color_text = ColorButton("#FFFFFF")
        self.color_text.setToolTip("Yazı rengi. Beyaz veya kırmızı en yaygın.")
        self.color_text.colorChanged.connect(self._on_setting_changed)
        layout.addRow("Renk:", self.color_text)

        self.combo_format = QComboBox()
        for label, pattern in stamp.FORMAT_PRESETS:
            self.combo_format.addItem(label, pattern)
        self.combo_format.setToolTip("Tarihin yazılış biçimi (gün/ay/yıl sırası vb.).")
        self.combo_format.currentIndexChanged.connect(self._on_format_preset)
        layout.addRow("Biçim:", self.combo_format)

        # Gizli tutulan ama kodun beklediği konum modu — gelişmişte de var; varsayılan same
        self.combo_text_mode = QComboBox()
        for key, label in TEXT_MODES.items():
            self.combo_text_mode.addItem(label, key)
        self.combo_text_mode.currentIndexChanged.connect(self._on_text_mode_changed)
        self.combo_text_mode.setVisible(False)
        layout.addRow(self.combo_text_mode)
        return box

    def _group_output(self) -> QGroupBox:
        box = QGroupBox("5. Kayıt yeri")
        layout = QFormLayout(box)

        layout.addRow(self._help(
            "İşlenmiş video nereye yazılsın? Varsayılan: kaynak dosyanın yanına."
        ))

        self.chk_same_dir = QCheckBox("Kaynak videoyla aynı klasöre yaz")
        self.chk_same_dir.setChecked(True)
        self.chk_same_dir.setToolTip("İşaretliyken çıktı, orijinal videonun bulunduğu klasöre gider.")
        self.chk_same_dir.toggled.connect(lambda on: self._wrap_output.setEnabled(not on))
        layout.addRow(self.chk_same_dir)

        row = QHBoxLayout()
        self.edit_outdir = QLineEdit()
        self.edit_outdir.setPlaceholderText("Başka bir klasör seçin…")
        row.addWidget(self.edit_outdir, 1)
        btn = QPushButton("…")
        btn.setFixedWidth(32)
        btn.setToolTip("Çıktı klasörü seç")
        btn.clicked.connect(self._pick_output_dir)
        row.addWidget(btn)
        self._wrap_output = self._wrap(row)
        self._wrap_output.setEnabled(False)
        layout.addRow("Klasör:", self._wrap_output)

        self.chk_audio = QCheckBox("Orijinal sesi koru")
        self.chk_audio.setChecked(True)
        self.chk_audio.setToolTip("Açıksa çıktı videoda kaynak ses de olur (FFmpeg gerekir).")
        layout.addRow(self.chk_audio)
        return box

    def _group_advanced(self) -> QGroupBox:
        box = QGroupBox("Gelişmiş ayarlar (çoğu zaman gerekmez)")
        box.setCheckable(True)
        box.setChecked(False)
        layout = QFormLayout(box)

        layout.addRow(self._help(
            "Koordinat, kenarlık, kalite gibi ince ayarlar. Günlük kullanımda kapalı bırakın."
        ))

        coords = QHBoxLayout()
        self.spin_ex, self.spin_ey, self.spin_ew, self.spin_eh = (QSpinBox() for _ in range(4))
        for label, spin in zip(("X", "Y", "G", "Yük"), (self.spin_ex, self.spin_ey, self.spin_ew, self.spin_eh)):
            spin.setRange(0, 20000)
            spin.setToolTip("Silinecek kutunun piksel koordinatları (önizlemede fareyle de çizilir).")
            spin.valueChanged.connect(self._on_erase_spin)
            coords.addWidget(QLabel(label))
            coords.addWidget(spin)
        layout.addRow("Silme kutusu:", self._wrap(coords))

        self.spin_samples = QSpinBox()
        self.spin_samples.setRange(3, 201)
        self.spin_samples.setValue(cleanplate.DEFAULT_SAMPLES)
        self.spin_samples.setToolTip(
            "Zamansal medyan seçiliyken videodan kaç kare örnek alınacağı. Daha fazla = daha yavaş."
        )
        self.spin_samples.valueChanged.connect(self._on_setting_changed)
        layout.addRow("Örnek kare:", self.spin_samples)

        self.color_solid = ColorButton("#000000")
        self.color_solid.setToolTip("Temizleme yöntemi 'Düz renk kutu' iken kullanılan renk.")
        self.color_solid.colorChanged.connect(self._on_setting_changed)
        layout.addRow("Düz kutu rengi:", self.color_solid)

        # Yazı konumu — ana panelde gizli combo_text_mode ile senkron
        self.combo_text_mode_adv = QComboBox()
        for key, label in TEXT_MODES.items():
            self.combo_text_mode_adv.addItem(label, key)
        self.combo_text_mode_adv.setToolTip(
            "Yeni yazının nereye konacağı. Varsayılan: silinen alanın sol üstü."
        )
        self.combo_text_mode_adv.currentIndexChanged.connect(self._on_text_mode_adv)
        layout.addRow("Yazı konumu:", self.combo_text_mode_adv)

        tcoords = QHBoxLayout()
        self.spin_tx, self.spin_ty = QSpinBox(), QSpinBox()
        for label, spin in zip("XY", (self.spin_tx, self.spin_ty)):
            spin.setRange(0, 20000)
            spin.setToolTip("Serbest konum modunda yazının sol üst köşesi.")
            spin.valueChanged.connect(self._on_text_spin)
            tcoords.addWidget(QLabel(label))
            tcoords.addWidget(spin)
        layout.addRow("Serbest X/Y:", self._wrap(tcoords))

        border = QHBoxLayout()
        self.spin_border = QSpinBox()
        self.spin_border.setRange(0, 12)
        self.spin_border.setToolTip("Yazı çevresindeki siyah çerçeve kalınlığı (OSD için 1 yeterli).")
        self.spin_border.valueChanged.connect(self._on_setting_changed)
        border.addWidget(self.spin_border)
        self.color_border = ColorButton("#000000")
        self.color_border.setToolTip("Çerçeve rengi.")
        self.color_border.colorChanged.connect(self._on_setting_changed)
        border.addWidget(self.color_border)
        layout.addRow("Kenarlık:", self._wrap(border))

        self.spin_opacity = QDoubleSpinBox()
        self.spin_opacity.setRange(0.05, 1.0)
        self.spin_opacity.setSingleStep(0.05)
        self.spin_opacity.setToolTip("1 = tam görünür, 0.5 = yarı saydam.")
        self.spin_opacity.valueChanged.connect(self._on_setting_changed)
        layout.addRow("Yazı opaklığı:", self.spin_opacity)

        self.chk_box = QCheckBox("Yazının arkasına zemin koy")
        self.chk_box.setToolTip("Yazının altına renkli bir kutu çizer (çoğu DVR'da yoktur).")
        self.chk_box.toggled.connect(self._on_setting_changed)
        layout.addRow(self.chk_box)

        bg = QHBoxLayout()
        self.color_box = ColorButton("#000000")
        self.color_box.colorChanged.connect(self._on_setting_changed)
        bg.addWidget(self.color_box)
        self.spin_box_opacity = QDoubleSpinBox()
        self.spin_box_opacity.setRange(0.0, 1.0)
        self.spin_box_opacity.setSingleStep(0.05)
        self.spin_box_opacity.valueChanged.connect(self._on_setting_changed)
        bg.addWidget(self.spin_box_opacity)
        layout.addRow("Zemin renk / opaklık:", self._wrap(bg))

        self.edit_format = QLineEdit()
        self.edit_format.setToolTip(
            "Özel tarih biçimi. Örnek: %d/%m/%Y %H:%M:%S  →  23/07/2026 10:00:00"
        )
        self.edit_format.textChanged.connect(self._on_setting_changed)
        layout.addRow("Özel biçim kodu:", self.edit_format)

        self.chk_turkish = QCheckBox("Gün ve ay adlarını Türkçe yaz")
        self.chk_turkish.setToolTip("Biçimde ay/gün adı varsa (Temmuz, Perşembe) Türkçe yazar.")
        self.chk_turkish.toggled.connect(self._on_setting_changed)
        layout.addRow(self.chk_turkish)

        self.spin_crf = QSpinBox()
        self.spin_crf.setRange(0, 51)
        self.spin_crf.setValue(18)
        self.spin_crf.setToolTip(
            "Video kalitesi. 18 ≈ çok iyi, 23 ≈ orta. Düşük sayı = daha iyi kalite, daha büyük dosya."
        )
        layout.addRow("Kalite (CRF):", self.spin_crf)

        self.combo_preset = QComboBox()
        self.combo_preset.addItems(PRESETS)
        self.combo_preset.setCurrentText("medium")
        self.combo_preset.setToolTip(
            "Kodlama hızı. veryfast = hızlı ama biraz daha büyük; medium = dengeli."
        )
        layout.addRow("Hız ön ayarı:", self.combo_preset)
        return box

    def _build_action_bar(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 2, 0, 0)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        layout.addWidget(self.progress, 1)

        self.lbl_eta = QLabel("")
        self.lbl_eta.setMinimumWidth(200)
        layout.addWidget(self.lbl_eta)

        self.btn_start = QPushButton("Kuyruğu işle")
        self.btn_start.setObjectName("primaryButton")
        self.btn_start.setMinimumWidth(140)
        self.btn_start.clicked.connect(self._start_queue)
        layout.addWidget(self.btn_start)

        self.btn_cancel = QPushButton("İptal")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_queue)
        layout.addWidget(self.btn_cancel)
        return bar

    @staticmethod
    def _wrap(layout) -> QWidget:
        widget = QWidget()
        layout.setContentsMargins(0, 0, 0, 0)
        widget.setLayout(layout)
        return widget

    # ---------------------------------------------------------- sürükle-bırak

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = []
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path and os.path.isfile(path) and os.path.splitext(path)[1].lower() in VIDEO_EXTS:
                paths.append(path)
        if paths:
            self._ingest_paths(paths)
            event.acceptProposedAction()

    # -------------------------------------------------------------- kuyruk

    def _add_videos(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Video seç", "", VIDEO_FILTER)
        if paths:
            self._ingest_paths(paths)

    def _default_profile(self) -> CameraProfile:
        """Son kullanılan profil varsa onu, yoksa boş profili döndürür."""
        name = str(self.settings.value("last_profile", "") or "")
        if name:
            try:
                return profile_store.load_profile(name)
            except (OSError, ValueError, FileNotFoundError):
                pass
        current = self._current_item()
        if current is not None:
            return current.profile.copy()
        return CameraProfile()

    def _ingest_paths(self, paths: list[str]) -> None:
        template = self._current_item().profile.copy() if self._current_item() else self._default_profile()
        added = 0
        for path in paths:
            try:
                info = probe_video(path)
            except VideoError as exc:
                self._log(f"Atlandı: {os.path.basename(path)} ({exc})")
                continue
            item = QueueItem(
                path=path,
                info=info,
                profile=template.copy(),
                start_time=fallback_start_time(path),
            )
            if guess_start_time(path) is None:
                self._log(f"{info.name}: dosya adında tarih bulunamadı, değiştirilme zamanı kullanıldı.")
            self.items.append(item)
            added += 1
        if added:
            self._refresh_table()
            self.table.selectRow(len(self.items) - 1)
            self._log(f"{added} video kuyruğa eklendi.")
            self._update_steps()

    def _remove_selected(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self.items):
            self.items.pop(row)
            self._close_source()
            self._refresh_table()
            if self.items:
                self.table.selectRow(min(row, len(self.items) - 1))
            else:
                self._select_item(-1)
            self._update_steps()

    def _clear_queue(self) -> None:
        self.items.clear()
        self._close_source()
        self._refresh_table()
        self._select_item(-1)
        self._update_steps()

    def _refresh_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.items))
        for row, item in enumerate(self.items):
            values = [
                os.path.basename(item.path),
                item.profile.name,
                item.start_time.strftime("%d.%m.%Y %H:%M:%S"),
                item.status,
            ]
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if column == 0:
                    cell.setToolTip(item.path)
                if column == 3:
                    if item.status == STATUS_DONE:
                        cell.setForeground(QColor("#2f7d32"))
                    elif item.status == STATUS_ERROR:
                        cell.setForeground(QColor("#c62828"))
                    elif item.status.startswith("%") or item.status == STATUS_RUNNING:
                        cell.setForeground(QColor("#1565c0"))
                self.table.setItem(row, column, cell)
        self.table.blockSignals(False)
        self._sync_output_buttons()

    def _update_row(self, row: int) -> None:
        if not (0 <= row < len(self.items)):
            return
        item = self.items[row]
        for column, value in enumerate([
            os.path.basename(item.path), item.profile.name,
            item.start_time.strftime("%d.%m.%Y %H:%M:%S"), item.status,
        ]):
            cell = self.table.item(row, column)
            if cell is not None:
                cell.setText(value)
        self._sync_output_buttons()

    def _current_item(self) -> QueueItem | None:
        row = self.table.currentRow()
        return self.items[row] if 0 <= row < len(self.items) else None

    def _apply_to_all(self) -> None:
        item = self._current_item()
        if item is None:
            return
        for other in self.items:
            if other is not item:
                other.profile = item.profile.copy()
        self._refresh_table()
        self._log(f"Ayarlar {len(self.items)} videoya uygulandı.")

    def _on_table_double_click(self, row: int, column: int) -> None:
        if not (0 <= row < len(self.items)):
            return
        item = self.items[row]
        if column == 2:
            text, ok = QInputDialog.getText(
                self, "Başlangıç zamanı",
                "gg.aa.yyyy ss:dd:ss",
                text=item.start_time.strftime("%d.%m.%Y %H:%M:%S"),
            )
            if not ok or not text.strip():
                return
            try:
                item.start_time = datetime.datetime.strptime(text.strip(), "%d.%m.%Y %H:%M:%S")
            except ValueError:
                QMessageBox.warning(self, "KameraDamga", "Tarih biçimi geçersiz.")
                return
            if self.table.currentRow() == row:
                self._loading = True
                self.edit_time.setDateTime(QDateTime(item.start_time))
                self._loading = False
                self._request_preview()
            self._update_row(row)
        elif column == 0 and item.output_path and os.path.isfile(item.output_path):
            self._open_path(item.output_path)

    def _toggle_log(self, visible: bool) -> None:
        self.log.setVisible(visible)
        self.btn_toggle_log.setText("▴ Günlük" if visible else "▾ Günlük")

    def _sync_output_buttons(self) -> None:
        item = self._current_item()
        ready = bool(item and item.output_path and os.path.isfile(item.output_path))
        self.btn_open_output.setEnabled(ready)
        self.btn_open_folder.setEnabled(ready)

    def _open_selected_output(self) -> None:
        item = self._current_item()
        if item and item.output_path:
            self._open_path(item.output_path)

    def _reveal_selected_output(self) -> None:
        item = self._current_item()
        if not item or not item.output_path:
            return
        path = item.output_path if os.path.exists(item.output_path) else os.path.dirname(item.output_path)
        self._reveal_path(path)

    @staticmethod
    def _open_path(path: str) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    @staticmethod
    def _reveal_path(path: str) -> None:
        if os.name == "nt":
            if os.path.isfile(path):
                subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
            else:
                subprocess.Popen(["explorer", os.path.normpath(path)])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(
                path if os.path.isdir(path) else os.path.dirname(path)
            ))

    # ------------------------------------------------------------- seçim

    def _select_item(self, row: int) -> None:
        item = self.items[row] if 0 <= row < len(self.items) else None
        self._raw_frame = None
        self._composed_frame = None
        self._show_original = False
        self.chk_compare.blockSignals(True)
        self.chk_compare.setChecked(False)
        self.chk_compare.blockSignals(False)
        self._zoom_override = False

        if item is None:
            self._close_source()
            self._set_editors_enabled(False)
            self.view.set_frame(None)
            self.slider.setRange(0, 0)
            self.lbl_info.setText("Video seçilmedi — dosyaları sürükleyip bırakabilirsiniz")
            self.lbl_frame.setText("-")
            self.lbl_time_preview.setText("Videoda görünecek: —")
            self.lbl_active_profile.setText("Aktif profil: (video seçin)")
            self._sync_output_buttons()
            self._update_steps()
            return

        self._set_editors_enabled(True)
        self._load_editors(item)
        self.lbl_info.setText(f"{item.info.name}  —  {item.info.summary()}")

        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, item.info.frame_count - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._frame_index = 0

        self._close_source()
        self._request_preview()
        self._sync_output_buttons()
        self._update_steps()

    def _load_editors(self, item: QueueItem) -> None:
        self._loading = True
        profile = item.profile
        style = profile.style

        self._set_combo_data(self.combo_method, profile.erase_method)
        self.spin_ex.setValue(profile.erase.x)
        self.spin_ey.setValue(profile.erase.y)
        self.spin_ew.setValue(profile.erase.w)
        self.spin_eh.setValue(profile.erase.h)
        self.spin_samples.setValue(int(profile.erase_options.get("samples", cleanplate.DEFAULT_SAMPLES)))
        self.color_solid.set_color(profile.erase_options.get("color") or "#000000")

        self._set_combo_data(self.combo_text_mode, profile.text_mode)
        self._set_combo_data(self.combo_text_mode_adv, profile.text_mode)
        self.spin_tx.setValue(profile.text_x)
        self.spin_ty.setValue(profile.text_y)

        self._select_font_value(style.font)
        self.spin_size.setValue(style.size)
        self.color_text.set_color(style.color)
        self.spin_border.setValue(style.border_width)
        self.color_border.set_color(style.border_color)
        self.spin_opacity.setValue(style.opacity)
        self.chk_box.setChecked(style.box)
        self.color_box.set_color(style.box_color)
        self.spin_box_opacity.setValue(style.box_opacity)
        self.chk_turkish.setChecked(style.turkish_names)
        self.edit_format.setText(profile.format)
        # Hazır biçim listesini senkronla
        fmt_index = self.combo_format.findData(profile.format)
        if fmt_index >= 0:
            self.combo_format.setCurrentIndex(fmt_index)

        self.edit_time.setDateTime(QDateTime(item.start_time))
        self._loading = False

        self._sync_method_widgets()
        self._sync_text_mode_widgets()
        self._update_time_preview()
        self._update_active_profile_label()

    def _collect_editors(self, item: QueueItem) -> None:
        profile = item.profile
        profile.erase = Rect(self.spin_ex.value(), self.spin_ey.value(),
                             self.spin_ew.value(), self.spin_eh.value())
        profile.erase_method = self.combo_method.currentData()
        profile.erase_options = {
            "samples": self.spin_samples.value(),
            "color": self.color_solid.color(),
        }
        profile.text_mode = self.combo_text_mode.currentData()
        profile.text_x = self.spin_tx.value()
        profile.text_y = self.spin_ty.value()
        profile.format = self.edit_format.text() or stamp.DEFAULT_FORMAT

        style = profile.style
        style.font = self.combo_font.currentData() or self.combo_font.currentText()
        style.size = self.spin_size.value()
        style.color = self.color_text.color()
        style.opacity = self.spin_opacity.value()
        style.border_width = self.spin_border.value()
        style.border_color = self.color_border.color()
        style.box = self.chk_box.isChecked()
        style.box_color = self.color_box.color()
        style.box_opacity = self.spin_box_opacity.value()
        style.turkish_names = self.chk_turkish.isChecked()

    @staticmethod
    def _set_combo_data(combo: QComboBox, value) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)

    def _set_editors_enabled(self, enabled: bool) -> None:
        for widget in (self.combo_method, self.combo_text_mode, self.combo_text_mode_adv,
                       self.combo_font, self.combo_style_preset, self.chk_all_fonts,
                       self.edit_format, self.edit_time, self.combo_format,
                       self.spin_size, self.spin_border, self.spin_opacity,
                       self.spin_box_opacity, self.spin_samples, self.chk_box,
                       self.chk_turkish, self.color_text, self.color_border,
                       self.color_box, self.color_solid, self.btn_apply_all,
                       self.btn_zoom_roi, self.chk_compare, self.btn_refresh,
                       self.btn_save_profile, self.combo_profile):
            widget.setEnabled(enabled)
        for spin in (self.spin_ex, self.spin_ey, self.spin_ew, self.spin_eh,
                     self.spin_tx, self.spin_ty):
            spin.setEnabled(enabled)

    # ------------------------------------------------------- adım şeridi

    def _update_steps(self) -> None:
        item = self._current_item()
        has_video = bool(self.items)
        has_time = bool(item and item.start_time)
        has_roi = bool(item and item.profile.erase.is_valid())
        done_any = any(i.status == STATUS_DONE for i in self.items)
        running = self.worker is not None

        # 1 Video → 2 Saat → 3 Alan → 4 İşle
        states = [
            "done" if has_video else "active",
            "done" if has_time else ("active" if has_video else "idle"),
            "done" if has_roi else ("active" if has_time else "idle"),
            "done" if done_any and not running else ("active" if has_roi or running else "idle"),
        ]
        # İlk idle olmayan active'i tek tut
        seen_active = False
        for i, state in enumerate(states):
            if state == "active":
                if seen_active:
                    states[i] = "idle"
                seen_active = True
            name = {"done": "stepDone", "active": "stepActive", "idle": "stepIdle"}[states[i]]
            self._step_labels[i].setObjectName(name)
            self._step_labels[i].style().unpolish(self._step_labels[i])
            self._step_labels[i].style().polish(self._step_labels[i])

    # ------------------------------------------------------- ayar değişimi

    def _on_setting_changed(self, *_) -> None:
        if self._loading:
            return
        item = self._current_item()
        if item is None:
            return
        self._collect_editors(item)
        self._update_row(self.table.currentRow())
        self._update_time_preview()
        self._update_active_profile_label()
        self._request_preview()
        self._update_steps()

    def _on_method_changed(self) -> None:
        self._sync_method_widgets()
        self._on_setting_changed()

    def _sync_method_widgets(self) -> None:
        method = self.combo_method.currentData()
        self.spin_samples.setEnabled(method == "temporal_median")
        self.color_solid.setEnabled(method == "solid")
        self.lbl_method_hint.setText(cleanplate.METHOD_HINTS.get(method, ""))

    def _on_text_mode_changed(self) -> None:
        if self._loading:
            return
        self._loading = True
        self._set_combo_data(self.combo_text_mode_adv, self.combo_text_mode.currentData())
        self._loading = False
        self._sync_text_mode_widgets()
        self._on_setting_changed()

    def _on_text_mode_adv(self) -> None:
        if self._loading:
            return
        self._loading = True
        self._set_combo_data(self.combo_text_mode, self.combo_text_mode_adv.currentData())
        self._loading = False
        self._sync_text_mode_widgets()
        self._on_setting_changed()

    def _sync_text_mode_widgets(self) -> None:
        manual = self.combo_text_mode.currentData() == "manual"
        self.spin_tx.setEnabled(manual)
        self.spin_ty.setEnabled(manual)

    def _on_erase_spin(self) -> None:
        if self._loading:
            return
        rect = Rect(self.spin_ex.value(), self.spin_ey.value(),
                    self.spin_ew.value(), self.spin_eh.value())
        self.view.set_overlay_rect(ERASE_KEY, rect)
        self._on_setting_changed()

    def _on_text_spin(self) -> None:
        if self._loading:
            return
        self._on_setting_changed()

    def _on_format_preset(self) -> None:
        if self._loading:
            return
        pattern = self.combo_format.currentData()
        if pattern:
            self.edit_format.setText(pattern)
            self._update_time_preview()

    def _reload_font_combo(self) -> None:
        current = None
        if hasattr(self, "combo_font") and self.combo_font.count():
            current = self.combo_font.currentData() or self.combo_font.currentText()
        self.combo_font.blockSignals(True)
        self.combo_font.clear()
        for value, label in stamp.recommended_font_choices(include_all=self._font_show_all):
            self.combo_font.addItem(label, value)
        self.combo_font.blockSignals(False)
        if current:
            self._select_font_value(current)

    def _select_font_value(self, value: str) -> None:
        index = self.combo_font.findData(value)
        if index < 0:
            # Bilinen bir dosya adıysa etiketsiz ekle
            self.combo_font.addItem(value, value)
            index = self.combo_font.findData(value)
        if index >= 0:
            self.combo_font.setCurrentIndex(index)

    def _on_toggle_all_fonts(self, checked: bool) -> None:
        self._font_show_all = checked
        self._reload_font_combo()
        self._on_setting_changed()

    def _on_style_preset(self) -> None:
        if self._loading:
            return
        fields = self.combo_style_preset.currentData()
        if not fields:
            return
        item = self._current_item()
        if item is None:
            return
        item.profile.style.apply_preset(fields)
        self._loading = True
        self._select_font_value(item.profile.style.font)
        self.spin_size.setValue(item.profile.style.size)
        self.color_text.set_color(item.profile.style.color)
        self.spin_border.setValue(item.profile.style.border_width)
        self.color_border.set_color(item.profile.style.border_color)
        self.chk_box.setChecked(item.profile.style.box)
        self.spin_opacity.setValue(item.profile.style.opacity)
        self._loading = False
        self._on_setting_changed()
        self.statusBar().showMessage(f"Stil uygulandı: {self.combo_style_preset.currentText()}")

    def _on_time_changed(self) -> None:
        if self._loading:
            return
        item = self._current_item()
        if item is None:
            return
        item.start_time = self.edit_time.dateTime().toPython().replace(microsecond=0)
        self._update_row(self.table.currentRow())
        self._update_time_preview()
        self._request_preview()
        self._update_steps()

    def _time_from_filename(self) -> None:
        item = self._current_item()
        if item is None:
            return
        guess = guess_start_time(item.path)
        if guess is None:
            QMessageBox.information(self, "KameraDamga", "Dosya adında tarih/saat kalıbı bulunamadı.")
            return
        self.edit_time.setDateTime(QDateTime(guess))

    def _time_now(self) -> None:
        self.edit_time.setDateTime(QDateTime.currentDateTime())

    def _update_time_preview(self) -> None:
        item = self._current_item()
        if item is None:
            self.lbl_time_preview.setText("Videoda görünecek: —")
            return
        fmt = self.edit_format.text() or item.profile.format or stamp.DEFAULT_FORMAT
        text = stamp.format_timestamp(item.start_time, fmt, item.profile.style.turkish_names)
        self.lbl_time_preview.setText(f"Videoda görünecek:  {text}")

    def _update_active_profile_label(self) -> None:
        item = self._current_item()
        if item is None:
            self.lbl_active_profile.setText("Aktif profil: (video seçin)")
            return
        name = item.profile.name or "Yeni profil"
        self.lbl_active_profile.setText(f"Aktif profil: {name}")

    def _on_profile_chosen(self, index: int) -> None:
        """Listeden profil seçilince otomatik yükle."""
        if index < 0 or self._current_item() is None:
            return
        self._load_profile()

    def _on_rect_changed(self, key: str, rect: Rect) -> None:
        if key != ERASE_KEY:
            return
        self._loading = True
        self.spin_ex.setValue(rect.x)
        self.spin_ey.setValue(rect.y)
        self.spin_ew.setValue(rect.w)
        self.spin_eh.setValue(rect.h)
        self._loading = False

    def _on_rect_committed(self, key: str, rect: Rect) -> None:
        item = self._current_item()
        if item is None:
            return
        if key == ERASE_KEY:
            self._on_erase_spin()
            return
        self._loading = True
        self._set_combo_data(self.combo_text_mode, "manual")
        self.spin_tx.setValue(rect.x)
        self.spin_ty.setValue(rect.y)
        self._loading = False
        self._sync_text_mode_widgets()
        self._on_setting_changed()

    # ------------------------------------------------------------ önizleme

    def _on_slider(self, value: int) -> None:
        self._frame_index = int(value)
        self._request_preview()

    def _apply_zoom(self) -> None:
        self._zoom_override = False
        value = self.combo_zoom.currentData()
        if value:
            self.view.set_zoom(float(value))
        else:
            viewport = self.scroll.viewport().size()
            self.view.zoom_to_fit(max(40, viewport.width() - 8), max(40, viewport.height() - 8))

    def _zoom_to_roi(self) -> None:
        item = self._current_item()
        if item is None or not item.profile.erase.is_valid():
            self.statusBar().showMessage("Önce silinecek alanı işaretleyin")
            return
        viewport = self.scroll.viewport().size()
        zoom = self.view.zoom_for_rect(
            item.profile.erase, viewport.width(), viewport.height(), fill=0.5
        )
        self._zoom_override = True
        self.view.set_zoom(zoom)
        center = self.view.screen_center_of(item.profile.erase)
        self.scroll.ensureVisible(center.x(), center.y(), viewport.width() // 3, viewport.height() // 3)
        self.statusBar().showMessage(f"Alana zoom: {zoom:.0%}")

    def _toggle_compare(self) -> None:
        if self._composed_frame is None:
            return
        self.chk_compare.toggle()

    def _on_compare_toggled(self, checked: bool) -> None:
        self._show_original = checked
        self._present_preview()

    def _present_preview(self) -> None:
        frame = self._raw_frame if self._show_original else self._composed_frame
        if frame is None:
            return
        self.view.set_frame(frame)
        # Orijinalde yazı overlay'ini gizle, silme alanını göster
        self.view.set_overlay_visible(TEXT_KEY, not self._show_original)

    def _request_preview(self) -> None:
        self._preview_timer.start()

    def _ensure_source(self, item: QueueItem) -> VideoSource | None:
        if self._source is not None and self._source_path == item.path:
            return self._source
        self._close_source()
        try:
            self._source = VideoSource(item.path, item.info)
            self._source_path = item.path
        except VideoError as exc:
            self._log(f"Önizleme açılamadı: {exc}")
            self._source = None
            self._source_path = ""
        return self._source

    def _close_source(self) -> None:
        if self._source is not None:
            self._source.close()
        self._source = None
        self._source_path = ""

    def _rebuild_preview(self) -> None:
        item = self._current_item()
        if item is None:
            return
        source = self._ensure_source(item)
        if source is None:
            return

        composer = FrameComposer(item.profile, item.start_time, item.info.fps)
        try:
            composer.prepare(source)
            frame = source.frame_at(self._frame_index)
        except Exception as exc:
            self._log(f"Önizleme hatası: {exc}")
            return
        if frame is None:
            self._log(f"Kare okunamadı: {self._frame_index}")
            return

        self._raw_frame = frame.copy()
        try:
            self._composed_frame = composer.process(frame, self._frame_index)
        except Exception as exc:
            self._log(f"Kare işlenemedi: {exc}")
            return

        self.view.set_overlay_rect(ERASE_KEY, item.profile.erase)
        self.view.set_overlay_rect(TEXT_KEY, Rect(*composer.text_rect(self._frame_index)))
        self._present_preview()

        # Sığdır seçiliyse ve kullanıcı alana zoom yapmadıysa görünümü yeniden sığdır.
        if self.combo_zoom.currentIndex() == 0 and not self._zoom_override:
            viewport = self.scroll.viewport().size()
            self.view.zoom_to_fit(max(40, viewport.width() - 8), max(40, viewport.height() - 8))

        seconds = self._frame_index / (item.info.fps or 25.0)
        moment = composer.text_for(self._frame_index)
        mode = "ORİJİNAL" if self._show_original else "İŞLENMİŞ"
        self.lbl_frame.setText(
            f"{self._frame_index} / {max(0, item.info.frame_count - 1)}"
            f"  ({seconds:6.2f} sn)  {moment}  [{mode}]"
        )
        self._update_steps()

    # -------------------------------------------------------------- profil

    def _reload_profile_list(self) -> None:
        current = self.combo_profile.currentText() or str(self.settings.value("last_profile", "") or "")
        self.combo_profile.clear()
        self.combo_profile.addItems(profile_store.list_profiles())
        if current:
            index = self.combo_profile.findText(current)
            if index >= 0:
                self.combo_profile.setCurrentIndex(index)

    def _remember_profile(self, name: str) -> None:
        if name:
            self.settings.setValue("last_profile", name)

    def _load_profile(self) -> None:
        item = self._current_item()
        name = self.combo_profile.currentText()
        if item is None or not name:
            return
        try:
            item.profile = profile_store.load_profile(name)
        except (OSError, ValueError, FileNotFoundError) as exc:
            QMessageBox.warning(self, "KameraDamga", f"Profil yüklenemedi: {exc}")
            return
        self._remember_profile(name)
        self._load_editors(item)
        self._update_row(self.table.currentRow())
        self._request_preview()
        self._log(f"Profil yüklendi: {name}")
        self.statusBar().showMessage(f"Profil yüklendi: {name}")
        self._update_steps()

    def _save_profile(self) -> None:
        item = self._current_item()
        if item is None:
            QMessageBox.information(self, "KameraDamga", "Önce bir video seçin, sonra profili kaydedin.")
            return
        self._collect_editors(item)
        suggestion = item.profile.name if item.profile.name != "Yeni profil" else \
            os.path.splitext(os.path.basename(item.path))[0]
        name, ok = QInputDialog.getText(
            self, "Profili kaydet",
            "Bu kameraya bir ad verin.\nÖrnek: Fizik giriş, Kamera 2, Koridor",
            text=suggestion,
        )
        if not ok or not name.strip():
            return
        item.profile.name = name.strip()
        path = profile_store.save_profile(item.profile)
        self._remember_profile(item.profile.name)
        self._reload_profile_list()
        index = self.combo_profile.findText(item.profile.name)
        if index >= 0:
            self.combo_profile.setCurrentIndex(index)
        self._update_row(self.table.currentRow())
        self._update_active_profile_label()
        self._log(f"Profil kaydedildi: {os.path.basename(path)}")
        self.statusBar().showMessage(f"Profil kaydedildi: {item.profile.name}")
        QMessageBox.information(
            self, "KameraDamga",
            f"“{item.profile.name}” kaydedildi.\n"
            "Aynı kameranın sonraki videolarında listeden seçmeniz yeterli.",
        )

    def _delete_profile(self) -> None:
        name = self.combo_profile.currentText()
        if not name:
            return
        answer = QMessageBox.question(self, "KameraDamga", f"'{name}' profili silinsin mi?")
        if answer != QMessageBox.Yes:
            return
        if profile_store.delete_profile(name):
            self._log(f"Profil silindi: {name}")
        self._reload_profile_list()

    # --------------------------------------------------------------- render

    def _pick_output_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Çıktı klasörü", self.edit_outdir.text())
        if directory:
            self.edit_outdir.setText(directory)

    def _start_queue(self) -> None:
        if self.worker is not None:
            return
        item = self._current_item()
        if item is not None:
            self._collect_editors(item)

        pending = [entry for entry in self.items if entry.status != STATUS_DONE]
        if not pending:
            QMessageBox.information(self, "KameraDamga", "İşlenecek video yok.")
            return

        invalid = [entry.info.name for entry in pending
                   if entry.profile.erase_method != "none" and not entry.profile.erase.is_valid()]
        if invalid:
            answer = QMessageBox.question(
                self, "KameraDamga",
                "Şu videolarda silinecek alan seçilmemiş:\n" + "\n".join(invalid[:8]) +
                "\n\nYalnızca yeni yazı eklenerek devam edilsin mi?",
            )
            if answer != QMessageBox.Yes:
                return

        out_dir = None if self.chk_same_dir.isChecked() else (self.edit_outdir.text().strip() or None)
        if out_dir and not os.path.isdir(out_dir):
            QMessageBox.warning(self, "KameraDamga", "Çıktı klasörü bulunamadı.")
            return

        jobs = []
        self._job_rows = []
        self._last_outputs = []
        for entry in pending:
            entry.output_path = default_output_path(entry.path, out_dir)
            entry.status = STATUS_QUEUED
            entry.warnings = []
            self._job_rows.append(self.items.index(entry))
            jobs.append(RenderJob(
                input_path=entry.path,
                output_path=entry.output_path,
                profile=entry.profile.copy(),
                start_time=entry.start_time,
                crf=self.spin_crf.value(),
                preset=self.combo_preset.currentText(),
                keep_audio=self.chk_audio.isChecked(),
            ))

        self._refresh_table()
        self._set_running(True)
        self._log(f"{len(jobs)} video işleniyor…")
        self._update_steps()

        self.worker = RenderWorker(jobs, self)
        self.worker.job_started.connect(self._on_job_started)
        self.worker.job_progress.connect(self._on_job_progress)
        self.worker.job_finished.connect(self._on_job_finished)
        self.worker.job_failed.connect(self._on_job_failed)
        self.worker.job_cancelled.connect(self._on_job_cancelled)
        self.worker.queue_finished.connect(self._on_queue_finished)
        self.worker.start()

    def _cancel_queue(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.btn_cancel.setEnabled(False)
            self._log("İptal istendi, mevcut kare bitince durdurulacak…")

    def _set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_add.setEnabled(not running)
        self.btn_remove.setEnabled(not running)
        self.btn_clear.setEnabled(not running)
        self.table.setEnabled(not running)
        if not running:
            self.progress.setValue(0)
            self.lbl_eta.setText("")

    def _row_for(self, job_index: int) -> int:
        rows = getattr(self, "_job_rows", [])
        return rows[job_index] if 0 <= job_index < len(rows) else -1

    def _set_status(self, job_index: int, text: str) -> None:
        row = self._row_for(job_index)
        if 0 <= row < len(self.items):
            self.items[row].status = text
            self._update_row(row)

    def _on_job_started(self, job_index: int, path: str) -> None:
        self._set_status(job_index, STATUS_RUNNING)
        self._log(f"Başladı: {os.path.basename(path)}")

    def _on_job_progress(self, job_index: int, current: int, total: int, remaining: float) -> None:
        percent = int(current * 100 / total) if total else 0
        self.progress.setValue(percent)
        self._set_status(job_index, f"%{percent}")
        minutes, seconds = divmod(int(remaining), 60)
        self.lbl_eta.setText(f"{current}/{total} kare  —  kalan ~{minutes:02d}:{seconds:02d}")

    def _on_job_finished(self, job_index: int, output_path: str, warnings: list) -> None:
        self._set_status(job_index, STATUS_DONE)
        self._last_outputs.append(output_path)
        row = self._row_for(job_index)
        if 0 <= row < len(self.items):
            self.items[row].output_path = output_path
            self.items[row].warnings = list(warnings)
        self._log(f"Bitti: {os.path.basename(output_path)}")
        for warning in warnings:
            self._log(f"  Uyarı: {warning}")

    def _on_job_failed(self, job_index: int, message: str) -> None:
        self._set_status(job_index, STATUS_ERROR)
        self._log(f"HATA: {message}")

    def _on_job_cancelled(self, job_index: int) -> None:
        self._set_status(job_index, STATUS_CANCELLED)

    def _on_queue_finished(self, succeeded: int, failed: int) -> None:
        self.worker = None
        self._set_running(False)
        self._log(f"Kuyruk bitti. Başarılı: {succeeded}, başarısız: {failed}")
        self.statusBar().showMessage(f"Kuyruk bitti — {succeeded} başarılı, {failed} başarısız")
        self._sync_output_buttons()
        self._update_steps()

        if succeeded:
            # İlk başarılı çıktıyı seç
            for row, item in enumerate(self.items):
                if item.status == STATUS_DONE and item.output_path:
                    self.table.selectRow(row)
                    break
            msg = QMessageBox(self)
            msg.setIcon(QMessageBox.Information)
            msg.setWindowTitle("KameraDamga")
            msg.setText(f"İşlem tamamlandı.\nBaşarılı: {succeeded}  ·  Başarısız: {failed}")
            open_btn = msg.addButton("Çıktıyı aç", QMessageBox.AcceptRole)
            folder_btn = msg.addButton("Klasörde göster", QMessageBox.ActionRole)
            msg.addButton("Kapat", QMessageBox.RejectRole)
            msg.exec()
            clicked = msg.clickedButton()
            item = self._current_item()
            if clicked is open_btn and item and item.output_path:
                self._open_path(item.output_path)
            elif clicked is folder_btn and item and item.output_path:
                self._reveal_path(item.output_path)

    # ---------------------------------------------------------------- genel

    def _check_ffmpeg(self) -> None:
        if ffmpeg_path() is None:
            self._log("FFmpeg bulunamadı. Çıktı sessiz olacak ve kodlama kalitesi düşük kalacak.")
            self.chk_audio.setChecked(False)
            self.chk_audio.setEnabled(False)

    def _log(self, message: str) -> None:
        self.log.appendPlainText(f"[{datetime.datetime.now():%H:%M:%S}] {message}")

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(5000)
        self._close_source()
        super().closeEvent(event)
