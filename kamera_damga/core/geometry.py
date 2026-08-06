"""Video koordinat sisteminde calisan basit dikdortgen tipi."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Rect:
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    def is_valid(self) -> bool:
        return self.w > 0 and self.h > 0

    def clamped(self, frame_width: int, frame_height: int) -> "Rect":
        """Dikdortgeni kare sinirlarinin icine sikistirir."""
        x = max(0, min(int(self.x), frame_width))
        y = max(0, min(int(self.y), frame_height))
        x2 = max(x, min(int(self.x2), frame_width))
        y2 = max(y, min(int(self.y2), frame_height))
        return Rect(x, y, x2 - x, y2 - y)

    def expanded(self, margin: int) -> "Rect":
        return Rect(self.x - margin, self.y - margin, self.w + 2 * margin, self.h + 2 * margin)

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_dict(cls, data: dict | None) -> "Rect":
        data = data or {}
        return cls(
            int(data.get("x", 0)),
            int(data.get("y", 0)),
            int(data.get("w", 0)),
            int(data.get("h", 0)),
        )

    @classmethod
    def from_corners(cls, x1: int, y1: int, x2: int, y2: int) -> "Rect":
        left, right = sorted((int(x1), int(x2)))
        top, bottom = sorted((int(y1), int(y2)))
        return cls(left, top, right - left, bottom - top)
