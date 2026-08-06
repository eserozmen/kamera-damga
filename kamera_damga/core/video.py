"""Video acma, meta bilgi okuma ve kareye erisim."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

DEFAULT_FPS = 25.0

# Windows'ta alt surec pencerelerinin acilmasini engeller.
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


class VideoError(RuntimeError):
    pass


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def ffprobe_path() -> str | None:
    return shutil.which("ffprobe")


def _probe(path: str) -> dict:
    exe = ffprobe_path()
    if not exe:
        return {}
    cmd = [
        exe, "-v", "error",
        "-show_entries", "stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration",
        "-of", "json", path,
    ]
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, creationflags=_NO_WINDOW
        )
        if out.returncode != 0:
            return {}
        return json.loads(out.stdout or "{}")
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def _audio_has_packets(path: str, stream_index: int) -> bool:
    """Bazi DVR kayitlari ses akisi basligi acar ama icinde paket yoktur."""
    exe = ffprobe_path()
    if not exe:
        return True  # dogrulanamazsa iyimser kal
    cmd = [
        exe, "-v", "error",
        "-select_streams", f"a:{stream_index}",
        "-show_entries", "packet=size",
        "-read_intervals", "%+#1",
        "-of", "csv=p=0",
        path,
    ]
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=20, creationflags=_NO_WINDOW
        )
        if out.returncode != 0:
            return False
        return any(line.strip() for line in (out.stdout or "").splitlines())
    except (OSError, subprocess.SubprocessError):
        return True


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    has_audio: bool
    video_codec: str = ""
    audio_codec: str = ""

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def summary(self) -> str:
        mins, secs = divmod(int(self.duration), 60)
        ses = self.audio_codec if self.has_audio else "yok"
        return (
            f"{self.width}x{self.height} | {self.fps:.3f} fps | "
            f"{self.frame_count} kare | {mins:02d}:{secs:02d} | ses: {ses}"
        )


def probe_video(path: str) -> VideoInfo:
    """Once ffprobe, eksik kalirsa OpenCV ile video meta bilgisini toplar."""
    if not os.path.isfile(path):
        raise VideoError(f"Dosya bulunamadi: {path}")

    width = height = frame_count = 0
    fps = 0.0
    duration = 0.0
    has_audio = False
    vcodec = acodec = ""

    data = _probe(path)
    audio_stream_ordinal = -1
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video" and not width:
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            vcodec = stream.get("codec_name") or ""
            rate = stream.get("r_frame_rate") or "0/0"
            try:
                num, _, den = rate.partition("/")
                fps = float(num) / float(den) if float(den) else 0.0
            except (ValueError, ZeroDivisionError):
                fps = 0.0
            try:
                frame_count = int(stream.get("nb_frames") or 0)
            except ValueError:
                frame_count = 0
        elif stream.get("codec_type") == "audio" and not has_audio:
            audio_stream_ordinal += 1
            # Sure/nb_frames yoksa bile paket var mi diye bak; yoksa sesi yok say.
            nb = stream.get("nb_frames")
            dur = stream.get("duration")
            looks_empty = (nb in (None, "N/A", "0", 0)) and (dur in (None, "N/A", "0", 0, 0.0))
            if looks_empty and not _audio_has_packets(path, audio_stream_ordinal):
                continue
            has_audio = True
            acodec = stream.get("codec_name") or ""
    try:
        duration = float(data.get("format", {}).get("duration") or 0.0)
    except ValueError:
        duration = 0.0

    if not (width and height and fps and frame_count):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise VideoError(f"Video acilamadi: {path}")
        width = width or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = height or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = fps or float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = frame_count or int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

    if not width or not height:
        raise VideoError(f"Video boyutlari okunamadi: {path}")
    if fps <= 0 or fps != fps:  # NaN kontrolu
        fps = DEFAULT_FPS
    if frame_count <= 0:
        frame_count = int(duration * fps) if duration else 0
    if duration <= 0 and frame_count:
        duration = frame_count / fps

    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration=duration,
        has_audio=has_audio,
        video_codec=vcodec,
        audio_codec=acodec,
    )


class VideoSource:
    """OpenCV tabanli kare okuyucu. Ileri okuma ve rastgele kareye atlama saglar."""

    def __init__(self, path: str, info: VideoInfo | None = None):
        self.info = info or probe_video(path)
        self.path = self.info.path
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise VideoError(f"Video acilamadi: {self.path}")
        self._position = 0

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read_next(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok:
            return None
        self._position += 1
        return frame

    def seek(self, index: int) -> None:
        index = max(0, int(index))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        self._position = index

    def frame_at(self, index: int) -> np.ndarray | None:
        """Belirli bir kareyi okur. Atlama basarisiz olursa bastan ileri sarar."""
        self.seek(index)
        frame = self.read_next()
        if frame is not None:
            return frame
        # Bazi codec/konteyner kombinasyonlarinda geri atlama gerekebiliyor.
        self.seek(0)
        for _ in range(index + 1):
            frame = self.read_next()
            if frame is None:
                return None
        return frame

    def iter_frames(self, start: int = 0) -> Iterator[tuple[int, np.ndarray]]:
        self.seek(start)
        index = start
        while True:
            frame = self.read_next()
            if frame is None:
                return
            yield index, frame
            index += 1

    def sample_frames(self, count: int) -> list[np.ndarray]:
        """Video boyunca esit araliklarla kare orneklemesi alir."""
        total = self.info.frame_count
        if total <= 0:
            # Kare sayisi bilinmiyorsa bastan sirayla oku.
            frames = []
            self.seek(0)
            while len(frames) < count:
                frame = self.read_next()
                if frame is None:
                    break
                frames.append(frame)
            return frames

        count = max(1, min(count, total))
        indexes = np.unique(np.linspace(0, total - 1, count).astype(int))
        frames = []
        for idx in indexes:
            frame = self.frame_at(int(idx))
            if frame is not None:
                frames.append(frame)
        if not frames:
            self.seek(0)
            frame = self.read_next()
            if frame is not None:
                frames.append(frame)
        return frames
