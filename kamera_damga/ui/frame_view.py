"""Önizleme karesi üzerinde fareyle bölge seçimi.

Widget'in boyutu her zaman `video boyutu x yakınlaştırma` kadardır ve bir
QScrollArea içine yerleştirilir; bu sayede ekran ve video koordinatları
arasındaki dönüşüm tek bir çarpandan ibarettir.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..core.geometry import Rect

HANDLE_PIXELS = 8
MIN_SIZE = 4
EMPTY_SIZE = (720, 480)

# nw, n, ne, e, se, s, sw, w
_CURSORS = [
    Qt.SizeFDiagCursor, Qt.SizeVerCursor, Qt.SizeBDiagCursor, Qt.SizeHorCursor,
    Qt.SizeFDiagCursor, Qt.SizeVerCursor, Qt.SizeBDiagCursor, Qt.SizeHorCursor,
]


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    height, width, _ = rgb.shape
    return QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()


@dataclass
class Overlay:
    key: str
    label: str
    color: QColor
    rect: Rect
    resizable: bool = True
    visible: bool = True


class FrameView(QWidget):
    """Kareyi gösterir, üzerine dikdörtgen çizdirir ve video koordinatı bildirir."""

    rectChanged = Signal(str, object)   # overlay anahtarı, Rect
    rectCommitted = Signal(str, object)
    cursorMoved = Signal(int, int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAcceptDrops(False)

        self._image: QImage | None = None
        self._video_size = (0, 0)
        self._zoom = 1.0
        self._overlays: dict[str, Overlay] = {}
        self._order: list[str] = []
        self._active = ""
        self._drag: tuple[str, int, QPoint, Rect] | None = None
        self._empty_title = "Video ekleyin"
        self._empty_hint = "Dosyaları buraya sürükleyin veya Ctrl+O ile seçin"
        self._apply_size()

    # -- kaynak ------------------------------------------------------------

    def set_frame(self, frame: np.ndarray | None) -> None:
        if frame is None:
            self._image = None
            self._video_size = (0, 0)
        else:
            self._image = bgr_to_qimage(frame)
            self._video_size = (frame.shape[1], frame.shape[0])
        self._apply_size()
        self.update()

    def set_empty_message(self, title: str, hint: str = "") -> None:
        self._empty_title = title
        self._empty_hint = hint
        self.update()

    def video_size(self) -> tuple[int, int]:
        return self._video_size

    def has_frame(self) -> bool:
        return self._image is not None

    # -- yakınlaştırma -----------------------------------------------------

    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, value: float) -> None:
        value = max(0.1, min(8.0, float(value)))
        if abs(value - self._zoom) < 1e-6:
            return
        self._zoom = value
        self._apply_size()
        self.update()

    def zoom_to_fit(self, available_width: int, available_height: int) -> None:
        width, height = self._video_size
        if not width or not height:
            return
        self.set_zoom(min(available_width / width, available_height / height))

    def zoom_for_rect(self, rect: Rect, available_width: int, available_height: int,
                      fill: float = 0.55) -> float:
        """Verilen dikdörtgeni görünür alanın fill oranında gösterecek zoom."""
        if not rect.is_valid() or available_width < 40 or available_height < 40:
            return self._zoom
        zx = (available_width * fill) / max(1, rect.w)
        zy = (available_height * fill) / max(1, rect.h)
        return max(0.25, min(8.0, min(zx, zy)))

    def screen_center_of(self, rect: Rect) -> QPoint:
        box = self._rect_on_screen(rect)
        return box.center().toPoint()

    def _apply_size(self) -> None:
        width, height = self._video_size
        if not width or not height:
            self.setMinimumSize(*EMPTY_SIZE)
            self.setMaximumSize(16777215, 16777215)
            self.resize(*EMPTY_SIZE)
            return
        self.setFixedSize(max(1, int(width * self._zoom)), max(1, int(height * self._zoom)))

    # -- katmanlar ---------------------------------------------------------

    def add_overlay(self, overlay: Overlay) -> None:
        if overlay.key not in self._overlays:
            self._order.append(overlay.key)
        self._overlays[overlay.key] = overlay
        if not self._active:
            self._active = overlay.key
        self.update()

    def set_overlay_rect(self, key: str, rect: Rect) -> None:
        overlay = self._overlays.get(key)
        if overlay is not None:
            overlay.rect = rect
            self.update()

    def set_overlay_visible(self, key: str, visible: bool) -> None:
        overlay = self._overlays.get(key)
        if overlay is not None and overlay.visible != visible:
            overlay.visible = visible
            self.update()

    def overlay_rect(self, key: str) -> Rect | None:
        overlay = self._overlays.get(key)
        return overlay.rect if overlay else None

    def active_overlay(self) -> str:
        return self._active

    def set_active_overlay(self, key: str) -> None:
        if key in self._overlays:
            self._active = key
            self.update()

    # -- koordinat dönüşümü ------------------------------------------------

    def _to_video(self, point: QPoint) -> tuple[int, int]:
        return int(round(point.x() / self._zoom)), int(round(point.y() / self._zoom))

    def _rect_on_screen(self, rect: Rect) -> QRectF:
        z = self._zoom
        return QRectF(rect.x * z, rect.y * z, rect.w * z, rect.h * z)

    def _handle_points(self, rect: Rect) -> list[QPoint]:
        box = self._rect_on_screen(rect)
        left, top, right, bottom = box.left(), box.top(), box.right(), box.bottom()
        cx, cy = box.center().x(), box.center().y()
        pairs = [
            (left, top), (cx, top), (right, top), (right, cy),
            (right, bottom), (cx, bottom), (left, bottom), (left, cy),
        ]
        return [QPoint(int(x), int(y)) for x, y in pairs]

    def _hit_handle(self, point: QPoint, rect: Rect) -> int:
        for index, handle in enumerate(self._handle_points(rect)):
            if abs(handle.x() - point.x()) <= HANDLE_PIXELS and abs(handle.y() - point.y()) <= HANDLE_PIXELS:
                return index
        return -1

    # -- fare --------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton or self._image is None:
            return
        overlay = self._overlays.get(self._active)
        if overlay is None:
            return

        point = event.position().toPoint()
        video_x, video_y = self._to_video(point)

        handle = self._hit_handle(point, overlay.rect) if overlay.resizable and overlay.rect.is_valid() else -1
        if handle >= 0:
            self._drag = (self._active, handle, point, Rect(**vars(overlay.rect)))
        elif overlay.rect.is_valid() and self._rect_on_screen(overlay.rect).contains(point):
            self._drag = (self._active, -1, point, Rect(**vars(overlay.rect)))
        elif overlay.resizable:
            overlay.rect = Rect(video_x, video_y, 0, 0)
            self._drag = (self._active, 4, point, Rect(video_x, video_y, 0, 0))
        else:
            overlay.rect = Rect(video_x, video_y, overlay.rect.w, overlay.rect.h)
            self._drag = (self._active, -1, point, Rect(**vars(overlay.rect)))
            self._emit_changed(overlay)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        point = event.position().toPoint()
        if self._image is not None:
            self.cursorMoved.emit(*self._to_video(point))

        if self._drag is None:
            self._update_cursor(point)
            return

        key, handle, origin, start = self._drag
        overlay = self._overlays.get(key)
        if overlay is None:
            return

        dx = int(round((point.x() - origin.x()) / self._zoom))
        dy = int(round((point.y() - origin.y()) / self._zoom))
        width, height = self._video_size

        if handle < 0:
            new_x = max(0, min(start.x + dx, max(0, width - start.w)))
            new_y = max(0, min(start.y + dy, max(0, height - start.h)))
            overlay.rect = Rect(new_x, new_y, start.w, start.h)
        else:
            left, top, right, bottom = start.x, start.y, start.x2, start.y2
            if handle in (0, 6, 7):
                left = start.x + dx
            if handle in (2, 3, 4):
                right = start.x2 + dx
            if handle in (0, 1, 2):
                top = start.y + dy
            if handle in (4, 5, 6):
                bottom = start.y2 + dy
            overlay.rect = Rect.from_corners(left, top, right, bottom).clamped(width, height)

        self._emit_changed(overlay)
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is None:
            return
        key, *_ = self._drag
        self._drag = None
        overlay = self._overlays.get(key)
        if overlay is None:
            return
        if overlay.resizable and (overlay.rect.w < MIN_SIZE or overlay.rect.h < MIN_SIZE):
            overlay.rect = Rect(overlay.rect.x, overlay.rect.y, 0, 0)
        self._emit_changed(overlay)
        self.rectCommitted.emit(key, overlay.rect)
        self.update()

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.ControlModifier and self._image is not None:
            step = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.set_zoom(self._zoom * step)
            event.accept()
        else:
            event.ignore()

    def keyPressEvent(self, event) -> None:
        """Ok tuşlarıyla seçili alanı piksel piksel kaydırır."""
        overlay = self._overlays.get(self._active)
        deltas = {
            Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0),
            Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1),
        }
        if overlay is None or self._image is None or event.key() not in deltas:
            super().keyPressEvent(event)
            return
        dx, dy = deltas[event.key()]
        if event.modifiers() & Qt.ShiftModifier:
            dx, dy = dx * 10, dy * 10
        overlay.rect = Rect(overlay.rect.x + dx, overlay.rect.y + dy, overlay.rect.w, overlay.rect.h)
        self._emit_changed(overlay)
        self.rectCommitted.emit(overlay.key, overlay.rect)
        self.update()

    def _update_cursor(self, point: QPoint) -> None:
        if self._image is None:
            self.setCursor(Qt.ArrowCursor)
            return
        overlay = self._overlays.get(self._active)
        if overlay is None or not overlay.rect.is_valid():
            self.setCursor(Qt.CrossCursor)
            return
        handle = self._hit_handle(point, overlay.rect) if overlay.resizable else -1
        if handle >= 0:
            self.setCursor(_CURSORS[handle])
        elif self._rect_on_screen(overlay.rect).contains(point):
            self.setCursor(Qt.SizeAllCursor)
        else:
            self.setCursor(Qt.CrossCursor)

    def _emit_changed(self, overlay: Overlay) -> None:
        self.rectChanged.emit(overlay.key, overlay.rect)

    # -- çizim -------------------------------------------------------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        if self._image is None:
            painter.fillRect(self.rect(), QColor(36, 38, 44))
            painter.setPen(QColor(230, 230, 235))
            title_font = QFont()
            title_font.setPointSize(14)
            title_font.setBold(True)
            painter.setFont(title_font)
            painter.drawText(self.rect().adjusted(20, -24, -20, -24), Qt.AlignCenter, self._empty_title)
            painter.setPen(QColor(150, 154, 162))
            hint_font = QFont()
            hint_font.setPointSize(10)
            painter.setFont(hint_font)
            painter.drawText(self.rect().adjusted(20, 28, -20, 28), Qt.AlignCenter, self._empty_hint)
            return

        painter.setRenderHint(QPainter.SmoothPixmapTransform, self._zoom < 1.0)
        painter.drawImage(QRectF(0, 0, self.width(), self.height()), self._image)

        label_font = QFont()
        label_font.setPointSize(8)
        painter.setFont(label_font)

        for key in self._order:
            overlay = self._overlays[key]
            if not overlay.visible or not overlay.rect.is_valid():
                continue
            is_active = key == self._active
            box = self._rect_on_screen(overlay.rect)

            pen = QPen(overlay.color, 2 if is_active else 1)
            pen.setStyle(Qt.SolidLine if is_active else Qt.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(box)

            if is_active:
                tint = QColor(overlay.color)
                tint.setAlpha(38)
                painter.fillRect(box, tint)

            text_point = box.topLeft().toPoint() + QPoint(2, -4)
            if text_point.y() < 10:
                text_point = box.bottomLeft().toPoint() + QPoint(2, 12)
            painter.setPen(QColor(0, 0, 0, 190))
            painter.drawText(text_point + QPoint(1, 1), overlay.label)
            painter.setPen(overlay.color)
            painter.drawText(text_point, overlay.label)

            if is_active and overlay.resizable:
                painter.setPen(QPen(QColor(255, 255, 255), 1))
                painter.setBrush(overlay.color)
                for handle in self._handle_points(overlay.rect):
                    painter.drawRect(handle.x() - 3, handle.y() - 3, 6, 6)
