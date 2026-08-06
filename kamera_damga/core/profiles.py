"""Kamera profillerinin JSON olarak saklanmasi.

Her kamera icin damga alani, silme yontemi, yazi konumu ve stil bir kez
ayarlanip profil olarak kaydedilir; sonraki videolarda listeden secilir.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field

from .cleanplate import DEFAULT_METHOD
from .geometry import Rect
from .stamp import DEFAULT_FORMAT, StampStyle

TEXT_MODES: dict[str, str] = {
    "same": "Silinen alanın sol üstü",
    "center": "Silinen alanın ortası",
    "manual": "Serbest konum",
}


def profiles_dir() -> str:
    """kamera-damga/profiles klasoru; yoksa olusturulur."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(root, "profiles")
    os.makedirs(path, exist_ok=True)
    return path


def slugify(name: str) -> str:
    text = unicodedata.normalize("NFKD", name or "profil")
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "profil"


@dataclass
class CameraProfile:
    name: str = "Yeni profil"
    erase: Rect = field(default_factory=Rect)
    erase_method: str = DEFAULT_METHOD
    erase_options: dict = field(default_factory=dict)
    text_mode: str = "same"
    text_x: int = 0
    text_y: int = 0
    style: StampStyle = field(default_factory=StampStyle)
    format: str = DEFAULT_FORMAT

    def copy(self) -> "CameraProfile":
        return CameraProfile.from_dict(self.to_dict())

    def text_origin(self, patch_width: int, patch_height: int) -> tuple[int, int]:
        """Yaminin sol ust kosesinin video koordinatindaki konumu."""
        if self.text_mode == "same":
            return self.erase.x, self.erase.y
        if self.text_mode == "center":
            return (
                self.erase.x + (self.erase.w - patch_width) // 2,
                self.erase.y + (self.erase.h - patch_height) // 2,
            )
        return self.text_x, self.text_y

    def to_dict(self) -> dict:
        data = self.erase.to_dict()
        data["method"] = self.erase_method
        if self.erase_options:
            data["options"] = dict(self.erase_options)
        return {
            "name": self.name,
            "erase": data,
            "text": {"x": self.text_x, "y": self.text_y, "mode": self.text_mode},
            "style": self.style.to_dict(),
            "format": self.format,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "CameraProfile":
        data = data or {}
        erase = data.get("erase") or {}
        text = data.get("text") or {}
        mode = str(text.get("mode", "same"))
        return cls(
            name=str(data.get("name", "Yeni profil")),
            erase=Rect.from_dict(erase),
            erase_method=str(erase.get("method", DEFAULT_METHOD)),
            erase_options=dict(erase.get("options") or {}),
            text_mode=mode if mode in TEXT_MODES else "same",
            text_x=int(text.get("x", 0)),
            text_y=int(text.get("y", 0)),
            style=StampStyle.from_dict(data.get("style")),
            format=str(data.get("format", DEFAULT_FORMAT)),
        )


def profile_path(name: str) -> str:
    return os.path.join(profiles_dir(), f"{slugify(name)}.json")


def list_profiles() -> list[str]:
    """Kayitli profil adlarini dondurur."""
    names = []
    for entry in sorted(os.listdir(profiles_dir())):
        if not entry.lower().endswith(".json"):
            continue
        try:
            with open(os.path.join(profiles_dir(), entry), "r", encoding="utf-8") as handle:
                names.append(str(json.load(handle).get("name") or os.path.splitext(entry)[0]))
        except (OSError, ValueError):
            continue
    return sorted(names, key=str.lower)


def load_profile(name: str) -> CameraProfile:
    path = profile_path(name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Profil bulunamadi: {name}")
    with open(path, "r", encoding="utf-8") as handle:
        return CameraProfile.from_dict(json.load(handle))


def save_profile(profile: CameraProfile) -> str:
    path = profile_path(profile.name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(profile.to_dict(), handle, ensure_ascii=False, indent=2)
    return path


def delete_profile(name: str) -> bool:
    path = profile_path(name)
    if os.path.isfile(path):
        os.remove(path)
        return True
    return False
