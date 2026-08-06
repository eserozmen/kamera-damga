"""DVR / CCTV OSD tarzı piksel font.

Güvenlik kameralarındaki tarih damgası TrueType (Arial vb.) değildir; düşük
çözünürlüklü bitmap yazıdır. Bu modül rakam ve temel karakterleri piksel
piksel çizer; kenarlar yumuşatılmaz, ince siyah çerçeve eklenir.
"""

from __future__ import annotations

import numpy as np

OSD_FONT_NAME = "__osd_pixel__"

# Her glif 5 sütun; satırlar '1' = dolu piksel (klasik 5x7 OSD).
_RAW: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("01110", "10001", "00001", "00110", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10001", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "10001", "01110"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01110", "10001", "10000", "01110", "00001", "10001", "01110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "a": ("00000", "00000", "01110", "00001", "01111", "10001", "01111"),
    "e": ("00000", "00000", "01110", "10001", "11111", "10000", "01110"),
    "i": ("00100", "00000", "01100", "00100", "00100", "00100", "01110"),
    "k": ("10000", "10000", "10010", "10100", "11000", "10100", "10010"),
    "m": ("00000", "00000", "11010", "10101", "10101", "10101", "10101"),
    "r": ("00000", "00000", "10110", "11001", "10000", "10000", "10000"),
    "o": ("00000", "00000", "01110", "10001", "10001", "10001", "01110"),
    "u": ("00000", "00000", "10001", "10001", "10001", "10011", "01101"),
    "c": ("00000", "00000", "01110", "10000", "10000", "10001", "01110"),
    "g": ("00000", "00000", "01111", "10001", "10001", "01111", "00001"),
    "s": ("00000", "00000", "01111", "10000", "01110", "00001", "11110"),
}

for src, dst in (
    ("ı", "i"), ("İ", "I"), ("ö", "o"), ("ü", "u"), ("ç", "c"), ("ş", "s"), ("ğ", "g"),
    ("Ö", "O"), ("Ü", "U"), ("Ç", "C"), ("Ş", "S"), ("Ğ", "G"),
):
    _RAW.setdefault(src, _RAW[dst])

GLYPH_W = 5
GLYPH_H = 7
GAP = 1


def _glyph_mask(ch: str) -> np.ndarray:
    rows = _RAW.get(ch) or _RAW.get(ch.upper())
    if rows is None:
        rows = ("11111", "10001", "10001", "10001", "10001", "10001", "11111")
    mask = np.zeros((GLYPH_H, GLYPH_W), dtype=np.uint8)
    for y, row in enumerate(rows):
        for x, bit in enumerate(row[:GLYPH_W]):
            if bit == "1":
                mask[y, x] = 1
    return mask


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    h, w = mask.shape
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(mask)
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            tys = slice(max(0, -dy), h - max(0, dy))
            txs = slice(max(0, -dx), w - max(0, dx))
            shifted[ys, xs] = mask[tys, txs]
            out = np.maximum(out, shifted)
    return out


def size_to_scale(size: int) -> int:
    """UI boyutunu piksel ölçeğine çevirir (17 ≈ 2x, 24 ≈ 3x)."""
    return max(1, min(6, round(max(6, int(size)) / 9)))


def render_text(
    text: str,
    *,
    scale: int = 2,
    color: tuple[int, int, int] = (255, 255, 255),
    outline_color: tuple[int, int, int] = (0, 0, 0),
    outline: int = 1,
    opacity: float = 1.0,
) -> np.ndarray:
    """Metni keskin kenarlı RGBA dizi olarak döndürür (anti-alias yok)."""
    scale = max(1, min(8, int(scale)))
    outline = max(0, min(3, int(outline)))
    text = text if text else " "
    alpha = int(255 * max(0.0, min(1.0, opacity)))

    base_w = max(1, len(text) * (GLYPH_W + GAP) - GAP)
    canvas = np.zeros((GLYPH_H, base_w), dtype=np.uint8)
    x = 0
    for ch in text:
        glyph = _glyph_mask(ch)
        canvas[:, x:x + GLYPH_W] = np.maximum(canvas[:, x:x + GLYPH_W], glyph)
        x += GLYPH_W + GAP

    big = np.repeat(np.repeat(canvas, scale, axis=0), scale, axis=1)

    if outline > 0:
        pad = outline
        body = np.zeros((big.shape[0] + 2 * pad, big.shape[1] + 2 * pad), dtype=np.uint8)
        body[pad:pad + big.shape[0], pad:pad + big.shape[1]] = big
        ring_src = _dilate(body, outline)
        ring = ((ring_src > 0) & (body == 0)).astype(np.uint8)
    else:
        body = big
        ring = np.zeros_like(big)

    h, w = body.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if outline > 0:
        sel = ring > 0
        rgba[sel, 0] = outline_color[0]
        rgba[sel, 1] = outline_color[1]
        rgba[sel, 2] = outline_color[2]
        rgba[sel, 3] = alpha
    sel = body > 0
    rgba[sel, 0] = color[0]
    rgba[sel, 1] = color[1]
    rgba[sel, 2] = color[2]
    rgba[sel, 3] = alpha
    return rgba
