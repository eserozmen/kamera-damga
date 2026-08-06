"""Kaydin uzerindeki eski tarih damgasini silme yontemleri.

Her yontem ortak bir arayuz sunar: once `prepare()` cagrilir (gerekiyorsa video
boyunca ornekleme yapar), sonra her kare icin `apply()` cagrilir.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .geometry import Rect

if TYPE_CHECKING:
    from .video import VideoSource

METHODS: dict[str, str] = {
    "inpaint": "Inpaint — çevreden yeniden üret (önerilen)",
    "neighbor": "Komşu piksel geçişi",
    "temporal_median": "Zamansal medyan",
    "solid": "Düz renk kutu",
    "blur": "Bulanıklaştır",
    "none": "Silme (yalnızca yazı ekle)",
}

METHOD_HINTS: dict[str, str] = {
    "inpaint": "Alanı çevresindeki piksellerden yeniden üretir. Çoğu kamerada en "
               "güvenli seçim; desenli zeminlerde de kabul edilebilir sonuç verir.",
    "neighbor": "Alanın üstündeki ve altındaki satırlar arasında dikey geçiş üretir. "
                "Düz veya dikey desenli zeminlerde en pürüzsüz sonucu verir.",
    "temporal_median": "Video boyunca örnek alıp değişen pikselleri eler. Yalnızca "
                       "damganın sürekli değiştiği durumlarda işe yarar; kayıt "
                       "boyunca sabit kalan tarih kısmını SİLEMEZ.",
    "solid": "Alanı aşağıda seçilen düz renkle kapatır. Sade zeminlerde hızlı sonuç verir.",
    "blur": "Alanı okunamayacak kadar bulanıklaştırır. Damga tamamen kaybolmaz.",
    "none": "Eski damga olduğu gibi kalır, üzerine yalnızca yeni yazı eklenir.",
}

DEFAULT_METHOD = "inpaint"
DEFAULT_SAMPLES = 31

# (dosya yolu, dikdortgen, ornek sayisi) -> hesaplanmis temiz zemin yamasi.
# Onizlemede her ayar degisiminde yeniden hesaplamayi onler.
_plate_cache: dict[tuple, np.ndarray] = {}


def clear_plate_cache() -> None:
    _plate_cache.clear()


def hex_to_bgr(value: str) -> tuple[int, int, int]:
    text = (value or "#000000").lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    try:
        r = int(text[0:2], 16)
        g = int(text[2:4], 16)
        b = int(text[4:6], 16)
    except (ValueError, IndexError):
        return (0, 0, 0)
    return (b, g, r)


class Eraser:
    """Tum silme yontemleri icin ortak taban."""

    def __init__(self, rect: Rect, options: dict | None = None):
        self.rect = rect
        self.options = options or {}

    def prepare(self, source: "VideoSource") -> None:
        """Gerekliyse video boyunca ornekleme yapar.

        Bu cagri video konumunu degistirebilir; cagiran taraf sonrasinda
        `source.seek(0)` yapmalidir.
        """

    def apply(self, frame: np.ndarray) -> None:
        """Kareyi yerinde degistirir."""

    def _roi(self, frame: np.ndarray) -> Rect:
        return self.rect.clamped(frame.shape[1], frame.shape[0])


class NoneEraser(Eraser):
    pass


class TemporalMedianEraser(Eraser):
    """Video boyunca ornekleme yapip degisen pikselleri eler.

    Yalnizca damganin kayit boyunca degistigi kisimlarda etkilidir; tarih gibi
    sabit kalan bolumler medyanda da sabit kaldigi icin silinmez.
    """

    def __init__(self, rect: Rect, options: dict | None = None):
        super().__init__(rect, options)
        self.plate: np.ndarray | None = None

    def prepare(self, source: "VideoSource") -> None:
        rect = self.rect.clamped(source.info.width, source.info.height)
        if not rect.is_valid():
            return
        samples = int(self.options.get("samples", DEFAULT_SAMPLES))
        key = (os.path.abspath(source.path), (rect.x, rect.y, rect.w, rect.h), samples)
        cached = _plate_cache.get(key)
        if cached is not None:
            self.plate = cached
            return

        frames = source.sample_frames(samples)
        if not frames:
            return
        stack = np.stack([f[rect.y:rect.y2, rect.x:rect.x2] for f in frames])
        plate = np.median(stack, axis=0).astype(np.uint8)
        self.plate = plate
        if len(_plate_cache) > 32:
            _plate_cache.clear()
        _plate_cache[key] = plate

    def apply(self, frame: np.ndarray) -> None:
        if self.plate is None:
            return
        rect = self._roi(frame)
        if not rect.is_valid():
            return
        patch = self.plate
        if patch.shape[:2] != (rect.h, rect.w):
            patch = cv2.resize(patch, (rect.w, rect.h), interpolation=cv2.INTER_LINEAR)
        frame[rect.y:rect.y2, rect.x:rect.x2] = patch


class InpaintEraser(Eraser):
    """Damga alanini cevresindeki piksellerden yeniden uretir."""

    def __init__(self, rect: Rect, options: dict | None = None):
        super().__init__(rect, options)
        self.margin = max(2, int(self.options.get("margin", 12)))
        self.radius = max(1, int(self.options.get("radius", 3)))

    def apply(self, frame: np.ndarray) -> None:
        rect = self._roi(frame)
        if not rect.is_valid():
            return
        work = rect.expanded(self.margin).clamped(frame.shape[1], frame.shape[0])
        crop = frame[work.y:work.y2, work.x:work.x2]
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        mask[rect.y - work.y:rect.y2 - work.y, rect.x - work.x:rect.x2 - work.x] = 255
        repaired = cv2.inpaint(crop, mask, self.radius, cv2.INPAINT_TELEA)
        frame[rect.y:rect.y2, rect.x:rect.x2] = repaired[
            rect.y - work.y:rect.y2 - work.y, rect.x - work.x:rect.x2 - work.x
        ]


class NeighborEraser(Eraser):
    """Alanin hemen ustundeki ve altindaki satirlar arasinda dikey gecis uretir."""

    def apply(self, frame: np.ndarray) -> None:
        rect = self._roi(frame)
        if not rect.is_valid():
            return
        height, _ = frame.shape[:2]
        top = frame[rect.y - 1, rect.x:rect.x2] if rect.y > 0 else None
        bottom = frame[rect.y2, rect.x:rect.x2] if rect.y2 < height else None
        if top is None and bottom is None:
            return
        if top is None:
            top = bottom
        if bottom is None:
            bottom = top
        weights = np.linspace(0.0, 1.0, rect.h, dtype=np.float32).reshape(-1, 1, 1)
        gradient = top.astype(np.float32) * (1.0 - weights) + bottom.astype(np.float32) * weights
        frame[rect.y:rect.y2, rect.x:rect.x2] = gradient.astype(np.uint8)


class SolidEraser(Eraser):
    """Alani duz bir renkle kapatir. Renk verilmezse cevre pikselden tahmin edilir."""

    def __init__(self, rect: Rect, options: dict | None = None):
        super().__init__(rect, options)
        self.color: tuple[int, int, int] | None = None
        value = self.options.get("color")
        if value:
            self.color = hex_to_bgr(value)

    def prepare(self, source: "VideoSource") -> None:
        if self.color is not None:
            return
        frame = source.frame_at(0)
        if frame is None:
            self.color = (0, 0, 0)
            return
        rect = self.rect.clamped(source.info.width, source.info.height)
        ring = rect.expanded(4).clamped(source.info.width, source.info.height)
        crop = frame[ring.y:ring.y2, ring.x:ring.x2].reshape(-1, 3)
        if crop.size == 0:
            self.color = (0, 0, 0)
        else:
            self.color = tuple(int(v) for v in np.median(crop, axis=0))

    def apply(self, frame: np.ndarray) -> None:
        rect = self._roi(frame)
        if not rect.is_valid():
            return
        frame[rect.y:rect.y2, rect.x:rect.x2] = self.color or (0, 0, 0)


class BlurEraser(Eraser):
    """Alani okunamayacak kadar bulaniklastirir."""

    def apply(self, frame: np.ndarray) -> None:
        rect = self._roi(frame)
        if not rect.is_valid():
            return
        strength = float(self.options.get("strength", 1.0))
        base = max(rect.w, rect.h) * 0.5 * max(0.1, strength)
        ksize = max(3, int(base) | 1)
        crop = frame[rect.y:rect.y2, rect.x:rect.x2]
        frame[rect.y:rect.y2, rect.x:rect.x2] = cv2.GaussianBlur(crop, (ksize, ksize), 0)


_REGISTRY: dict[str, type[Eraser]] = {
    "temporal_median": TemporalMedianEraser,
    "inpaint": InpaintEraser,
    "neighbor": NeighborEraser,
    "solid": SolidEraser,
    "blur": BlurEraser,
    "none": NoneEraser,
}


def create_eraser(method: str, rect: Rect, options: dict | None = None) -> Eraser:
    cls = _REGISTRY.get(method or DEFAULT_METHOD, NoneEraser)
    return cls(rect, options)
