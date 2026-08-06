"""Yeni tarih damgasının çizimi.

İki çizim yolu vardır:
- `osd`: DVR/CCTV piksel fontu (önerilen) — yumuşak TrueType değildir
- `smooth`: sistem fontu (Arial vb.)

Yazı yalnızca kendi alanı kadar küçük bir RGBA yamaya çizilir ve metin
değişmediği sürece önbellekten kullanılır.
"""

from __future__ import annotations

import datetime
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import osd_font

FORMAT_PRESETS: list[tuple[str, str]] = [
    ("23/07/2026 10:00:00", "%d/%m/%Y %H:%M:%S"),
    ("2026-07-23 10:00:00", "%Y-%m-%d %H:%M:%S"),
    ("23-07-2026 10:00:00", "%d-%m-%Y %H:%M:%S"),
    ("23.07.2026 10:00:00", "%d.%m.%Y %H:%M:%S"),
    ("2026/07/23 10:00:00", "%Y/%m/%d %H:%M:%S"),
    ("10:00:00 23-07-2026", "%H:%M:%S %d-%m-%Y"),
    ("23 Temmuz 2026 Perşembe 10:00:00", "%d %B %Y %A %H:%M:%S"),
    ("2026-07-23 10:00", "%Y-%m-%d %H:%M"),
]

DEFAULT_FORMAT = "%d/%m/%Y %H:%M:%S"

TR_DAYS = {
    "Monday": "Pazartesi", "Tuesday": "Salı", "Wednesday": "Çarşamba",
    "Thursday": "Perşembe", "Friday": "Cuma", "Saturday": "Cumartesi",
    "Sunday": "Pazar",
}
TR_MONTHS = {
    "January": "Ocak", "February": "Şubat", "March": "Mart", "April": "Nisan",
    "May": "Mayıs", "June": "Haziran", "July": "Temmuz", "August": "Ağustos",
    "September": "Eylül", "October": "Ekim", "November": "Kasım", "December": "Aralık",
}

_FONT_DIRS = [
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
    "/usr/share/fonts",
    "/Library/Fonts",
    os.path.expanduser("~/.fonts"),
]

# Kısa önerilen liste — yüzlerce sistem fontu yerine.
RECOMMENDED_FONTS: list[tuple[str, str]] = [
    (osd_font.OSD_FONT_NAME, "DVR OSD (piksel) — önerilen"),
    ("consolab.ttf", "Consolas Bold"),
    ("courbd.ttf", "Courier New Bold"),
    ("lucon.ttf", "Lucida Console"),
    ("arialbd.ttf", "Arial Bold"),
    ("arial.ttf", "Arial"),
    ("segoeuib.ttf", "Segoe UI Bold"),
    ("tahomabd.ttf", "Tahoma Bold"),
]

FALLBACK_FONTS = ["arialbd.ttf", "arial.ttf", "consola.ttf", "segoeui.ttf", "DejaVuSans.ttf"]

# Stil ön ayarları: (görünen ad, StampStyle alanları)
STYLE_PRESETS: list[tuple[str, dict]] = [
    ("DVR OSD beyaz", {
        "font": osd_font.OSD_FONT_NAME, "size": 18, "color": "#FFFFFF",
        "border_width": 1, "border_color": "#000000", "box": False, "opacity": 1.0,
    }),
    ("DVR OSD kırmızı", {
        "font": osd_font.OSD_FONT_NAME, "size": 18, "color": "#FF2020",
        "border_width": 1, "border_color": "#000000", "box": False, "opacity": 1.0,
    }),
    ("DVR OSD sarı", {
        "font": osd_font.OSD_FONT_NAME, "size": 18, "color": "#FFE14A",
        "border_width": 1, "border_color": "#000000", "box": False, "opacity": 1.0,
    }),
    ("Kamera etiketi (beyaz)", {
        "font": osd_font.OSD_FONT_NAME, "size": 16, "color": "#FFFFFF",
        "border_width": 1, "border_color": "#000000", "box": False, "opacity": 1.0,
    }),
    ("Yumuşak Arial", {
        "font": "arialbd.ttf", "size": 17, "color": "#FFFFFF",
        "border_width": 1, "border_color": "#000000", "box": False, "opacity": 1.0,
    }),
]


@lru_cache(maxsize=1)
def list_system_fonts() -> list[str]:
    names: set[str] = set()
    for directory in _FONT_DIRS:
        if not directory or not os.path.isdir(directory):
            continue
        try:
            for entry in os.scandir(directory):
                if entry.is_file() and entry.name.lower().endswith((".ttf", ".otf", ".ttc")):
                    names.add(entry.name)
        except OSError:
            continue
    return sorted(names, key=str.lower)


def recommended_font_choices(include_all: bool = False) -> list[tuple[str, str]]:
    """Combo için (değer, etiket) listesi."""
    choices: list[tuple[str, str]] = []
    seen: set[str] = set()
    for value, label in RECOMMENDED_FONTS:
        if value == osd_font.OSD_FONT_NAME or resolve_font_path(value):
            choices.append((value, label))
            seen.add(value)
    if include_all:
        for name in list_system_fonts():
            if name not in seen:
                choices.append((name, name))
    return choices


def resolve_font_path(name: str) -> str | None:
    if not name or name == osd_font.OSD_FONT_NAME:
        return None
    if os.path.isfile(name):
        return name
    for directory in _FONT_DIRS:
        if not directory:
            continue
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate):
            return candidate
    return None


@lru_cache(maxsize=64)
def load_font(name: str, size: int) -> ImageFont.ImageFont:
    size = max(1, int(size))
    for candidate in [name, *FALLBACK_FONTS]:
        if not candidate or candidate == osd_font.OSD_FONT_NAME:
            continue
        path = resolve_font_path(candidate) or candidate
        try:
            return ImageFont.truetype(path, size)
        except (OSError, ValueError):
            continue
    return ImageFont.load_default()


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    text = (value or "#FFFFFF").lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    try:
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    except (ValueError, IndexError):
        return (255, 255, 255)


def format_timestamp(moment: datetime.datetime, fmt: str, turkish: bool = True) -> str:
    text = moment.strftime(fmt or DEFAULT_FORMAT)
    if turkish:
        for english, turkce in TR_DAYS.items():
            text = text.replace(english, turkce)
        for english, turkce in TR_MONTHS.items():
            text = text.replace(english, turkce)
    return text


def timestamp_at(start: datetime.datetime, frame_index: int, fps: float) -> datetime.datetime:
    fps = fps if fps and fps > 0 else 25.0
    return start + datetime.timedelta(seconds=frame_index / fps)


def is_osd_font(name: str) -> bool:
    return (name or "") == osd_font.OSD_FONT_NAME


@dataclass
class StampStyle:
    font: str = osd_font.OSD_FONT_NAME
    size: int = 18
    color: str = "#FFFFFF"
    opacity: float = 1.0
    border_width: int = 1
    border_color: str = "#000000"
    box: bool = False
    box_color: str = "#000000"
    box_opacity: float = 0.4
    padding_x: int = 4
    padding_y: int = 2
    turkish_names: bool = True

    def to_dict(self) -> dict:
        return {
            "font": self.font, "size": self.size, "color": self.color,
            "opacity": self.opacity, "border_width": self.border_width,
            "border_color": self.border_color, "box": self.box,
            "box_color": self.box_color, "box_opacity": self.box_opacity,
            "padding_x": self.padding_x, "padding_y": self.padding_y,
            "turkish_names": self.turkish_names,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "StampStyle":
        data = data or {}
        default = cls()
        return cls(
            font=str(data.get("font", default.font)),
            size=int(data.get("size", default.size)),
            color=str(data.get("color", default.color)),
            opacity=float(data.get("opacity", default.opacity)),
            border_width=int(round(float(data.get("border_width", default.border_width)))),
            border_color=str(data.get("border_color", default.border_color)),
            box=bool(data.get("box", default.box)),
            box_color=str(data.get("box_color", default.box_color)),
            box_opacity=float(data.get("box_opacity", default.box_opacity)),
            padding_x=int(data.get("padding_x", default.padding_x)),
            padding_y=int(data.get("padding_y", default.padding_y)),
            turkish_names=bool(data.get("turkish_names", default.turkish_names)),
        )

    def apply_preset(self, fields: dict) -> None:
        for key, value in fields.items():
            if hasattr(self, key):
                setattr(self, key, value)


class StampRenderer:
    """Verilen stille metni RGBA yamaya çizer ve kareye harmanlar."""

    def __init__(self, style: StampStyle):
        self.style = style
        self._cache: dict[str, np.ndarray] = {}

    def patch(self, text: str) -> np.ndarray:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        patch = self._render(text)
        if len(self._cache) > 8:
            self._cache.clear()
        self._cache[text] = patch
        return patch

    def size_for(self, text: str) -> tuple[int, int]:
        patch = self.patch(text)
        return patch.shape[1], patch.shape[0]

    def _render(self, text: str) -> np.ndarray:
        if is_osd_font(self.style.font):
            return self._render_osd(text)
        return self._render_smooth(text)

    def _render_osd(self, text: str) -> np.ndarray:
        style = self.style
        scale = osd_font.size_to_scale(style.size)
        outline = 1 if style.border_width > 0 else 0
        patch = osd_font.render_text(
            text or " ",
            scale=scale,
            color=hex_to_rgb(style.color),
            outline_color=hex_to_rgb(style.border_color),
            outline=outline,
            opacity=style.opacity,
        )
        if not style.box:
            return patch

        pad_x = max(0, int(style.padding_x))
        pad_y = max(0, int(style.padding_y))
        h, w = patch.shape[:2]
        canvas = np.zeros((h + 2 * pad_y, w + 2 * pad_x, 4), dtype=np.uint8)
        box_alpha = int(255 * max(0.0, min(1.0, style.box_opacity)))
        canvas[:, :] = (*hex_to_rgb(style.box_color), box_alpha)
        region = canvas[pad_y:pad_y + h, pad_x:pad_x + w]
        a = patch[:, :, 3:4].astype(np.float32) / 255.0
        for c in range(3):
            region[:, :, c] = (
                patch[:, :, c].astype(np.float32) * a[:, :, 0]
                + region[:, :, c].astype(np.float32) * (1.0 - a[:, :, 0])
            ).astype(np.uint8)
        region[:, :, 3] = np.maximum(region[:, :, 3], patch[:, :, 3])
        return canvas

    def _render_smooth(self, text: str) -> np.ndarray:
        style = self.style
        font = load_font(style.font, style.size)
        stroke = max(0, int(style.border_width))

        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        bbox = probe.textbbox((0, 0), text or " ", font=font, stroke_width=stroke)
        pad_x = max(0, int(style.padding_x)) if style.box else stroke
        pad_y = max(0, int(style.padding_y)) if style.box else stroke
        width = max(1, bbox[2] - bbox[0] + 2 * pad_x)
        height = max(1, bbox[3] - bbox[1] + 2 * pad_y)

        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)

        if style.box:
            box_alpha = int(255 * max(0.0, min(1.0, style.box_opacity)))
            draw.rectangle([0, 0, width - 1, height - 1], fill=(*hex_to_rgb(style.box_color), box_alpha))

        text_alpha = int(255 * max(0.0, min(1.0, style.opacity)))
        draw.text(
            (pad_x - bbox[0], pad_y - bbox[1]),
            text,
            font=font,
            fill=(*hex_to_rgb(style.color), text_alpha),
            stroke_width=stroke,
            stroke_fill=(*hex_to_rgb(style.border_color), text_alpha),
        )
        return np.array(image)

    def draw(self, frame: np.ndarray, text: str, position: tuple[int, int]) -> None:
        patch = self.patch(text)
        ph, pw = patch.shape[:2]
        fh, fw = frame.shape[:2]
        x, y = int(position[0]), int(position[1])

        fx0, fy0 = max(0, x), max(0, y)
        fx1, fy1 = min(fw, x + pw), min(fh, y + ph)
        if fx1 <= fx0 or fy1 <= fy0:
            return

        sub = patch[fy0 - y:fy1 - y, fx0 - x:fx1 - x]
        alpha = sub[:, :, 3:4].astype(np.float32) / 255.0
        if not alpha.any():
            return
        # OSD için keskin kenar: yarı saydam pikselleri sertleştir
        if is_osd_font(self.style.font):
            alpha = (alpha >= 0.5).astype(np.float32)
        rgb = sub[:, :, 2::-1].astype(np.float32)  # RGBA -> BGR
        region = frame[fy0:fy1, fx0:fx1]
        region[:] = (rgb * alpha + region.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
