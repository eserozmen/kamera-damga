"""Kare isleme dongusu ve FFmpeg ile kodlama.

Islenen kareler ham olarak FFmpeg'e borulanir; goruntu H.264 olarak yeniden
kodlanirken orijinal dosyadaki ses akisi ayni ciktiya muxlanir. FFmpeg yoksa
OpenCV'ye dusulur, bu durumda ses korunamaz.
"""

from __future__ import annotations

import datetime
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .cleanplate import create_eraser
from .profiles import CameraProfile
from .stamp import StampRenderer, format_timestamp, timestamp_at
from .video import VideoInfo, VideoSource, ffmpeg_path, probe_video

ProgressCallback = Callable[[int, int], None]
CancelCallback = Callable[[], bool]

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower"]


class RenderError(RuntimeError):
    pass


class RenderCancelled(RuntimeError):
    """Kullanici islemi iptal ettiginde firlatilir."""


class FrameComposer:
    """Tek bir karede eski damgayi silip yenisini yazar.

    Onizleme ve render ayni sinifi kullanir, boylece ekranda gorunen sonuc
    cikti dosyasiyla birebir aynidir.
    """

    def __init__(self, profile: CameraProfile, start_time: datetime.datetime, fps: float):
        self.profile = profile
        self.start_time = start_time
        self.fps = fps if fps and fps > 0 else 25.0
        self.eraser = create_eraser(profile.erase_method, profile.erase, profile.erase_options)
        self.stamp = StampRenderer(profile.style)
        self._reference_size: tuple[int, int] | None = None

    def prepare(self, source: VideoSource) -> None:
        self.eraser.prepare(source)
        source.seek(0)

    def text_for(self, frame_index: int) -> str:
        moment = timestamp_at(self.start_time, frame_index, self.fps)
        return format_timestamp(moment, self.profile.format, self.profile.style.turkish_names)

    def _layout_size(self, text: str) -> tuple[int, int]:
        """Konumlandirma icin sabit bir olcu kullanir.

        Oransal fontlarda rakam genislikleri farkli olabildigi icin, ortalama
        modunda yazinin her saniye bir piksel oynamamasi adina rakamlar
        sabitlenmis bir referans metnin olcusu esas alinir.
        """
        if self._reference_size is None:
            self._reference_size = self.stamp.size_for(re.sub(r"\d", "0", text))
        return self._reference_size

    def process(self, frame: np.ndarray, frame_index: int) -> np.ndarray:
        self.eraser.apply(frame)
        text = self.text_for(frame_index)
        width, height = self._layout_size(text)
        self.stamp.draw(frame, text, self.profile.text_origin(width, height))
        return frame

    def text_rect(self, frame_index: int = 0) -> tuple[int, int, int, int]:
        """Yazinin video koordinatlarindaki yerlesimi (x, y, w, h)."""
        text = self.text_for(frame_index)
        width, height = self._layout_size(text)
        x, y = self.profile.text_origin(width, height)
        return x, y, width, height


@dataclass
class RenderJob:
    input_path: str
    output_path: str
    profile: CameraProfile
    start_time: datetime.datetime
    crf: int = 18
    preset: str = "medium"
    keep_audio: bool = True


@dataclass
class RenderResult:
    output_path: str
    frames: int = 0
    elapsed: float = 0.0
    used_ffmpeg: bool = True
    audio_kept: bool = False
    warnings: list[str] = field(default_factory=list)


def default_output_path(input_path: str, output_dir: str | None = None) -> str:
    directory = output_dir or os.path.dirname(os.path.abspath(input_path))
    stem = os.path.splitext(os.path.basename(input_path))[0]
    candidate = os.path.join(directory, f"{stem}_damgali.mp4")
    counter = 2
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{stem}_damgali_{counter}.mp4")
        counter += 1
    return candidate


def _build_ffmpeg_command(exe: str, job: RenderJob, info: VideoInfo, with_audio: bool) -> list[str]:
    cmd = [
        exe, "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{info.width}x{info.height}",
        "-r", f"{info.fps:.6f}",
        "-i", "pipe:0",
    ]
    if with_audio:
        # `?` istege bagli esleme: kaynaktaki ses akisi bos/hataliysa
        # FFmpeg videoyu yine de tamamlar, cikti sessiz kalir.
        cmd += ["-i", info.path, "-map", "0:v:0", "-map", "1:a:0?"]
    else:
        cmd += ["-map", "0:v:0"]

    cmd += [
        "-c:v", "libx264",
        "-crf", str(int(job.crf)),
        "-preset", job.preset if job.preset in PRESETS else "medium",
        "-pix_fmt", "yuv420p",
    ]
    # yuv420p tek sayili genislik/yukseklik kabul etmez.
    if info.width % 2 or info.height % 2:
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    if with_audio:
        # Bilerek -shortest kullanilmiyor: bazi DVR kayitlarinda ses akisi
        # basligi var ama icinde hic paket yok; bu bayrak o durumda ciktiyi
        # bos birakiyor. Bit hizi da belirtilmiyor, kaynak 8 kHz mono olabilir.
        cmd += ["-c:a", "aac"]
    cmd += [job.output_path]
    return cmd


class Renderer:
    """Bir isi bastan sona isler. Iptal ve ilerleme bildirimi destekler."""

    def run(
        self,
        job: RenderJob,
        progress: ProgressCallback | None = None,
        should_cancel: CancelCallback | None = None,
    ) -> RenderResult:
        started = time.monotonic()
        info = probe_video(job.input_path)
        os.makedirs(os.path.dirname(os.path.abspath(job.output_path)), exist_ok=True)

        result = RenderResult(output_path=job.output_path)
        exe = ffmpeg_path()
        if exe is None:
            result.used_ffmpeg = False
            result.warnings.append(
                "FFmpeg bulunamadi. Cikti OpenCV ile yazildi; ses korunamadi ve "
                "kodlama kalitesi dusuk olabilir."
            )

        with VideoSource(job.input_path, info) as source:
            composer = FrameComposer(job.profile, job.start_time, info.fps)
            composer.prepare(source)

            if exe is None:
                frames = self._write_with_opencv(source, composer, job, info, progress, should_cancel)
            else:
                with_audio = bool(job.keep_audio and info.has_audio)
                if job.keep_audio and not info.has_audio:
                    result.warnings.append(
                        "Kaynak videoda kullanilabilir ses akisi yok "
                        "(baslik olabilir ama paket yok)."
                    )
                frames = self._write_with_ffmpeg(
                    exe, source, composer, job, info, with_audio, progress, should_cancel
                )
                # Ciktiya gercekten ses yazildi mi kontrol et.
                if with_audio:
                    out_info = probe_video(job.output_path)
                    result.audio_kept = out_info.has_audio
                    if not out_info.has_audio:
                        result.warnings.append(
                            "Ses aktarilamadi; kaynak akisi bos veya uyumsuz olabilir."
                        )
                else:
                    result.audio_kept = False

        result.frames = frames
        result.elapsed = time.monotonic() - started
        return result

    def _write_with_ffmpeg(
        self,
        exe: str,
        source: VideoSource,
        composer: FrameComposer,
        job: RenderJob,
        info: VideoInfo,
        with_audio: bool,
        progress: ProgressCallback | None,
        should_cancel: CancelCallback | None,
    ) -> int:
        cmd = _build_ffmpeg_command(exe, job, info, with_audio)
        total = info.frame_count
        written = 0
        cancelled = False

        # stderr'i dosyaya yonlendiriyoruz; boru dolarsa kilitlenme yasanmasin.
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as errfile:
            try:
                proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                    stderr=errfile, creationflags=_NO_WINDOW,
                )
            except OSError as exc:
                raise RenderError(f"FFmpeg baslatilamadi: {exc}") from exc

            try:
                for index, frame in source.iter_frames():
                    if should_cancel is not None and should_cancel():
                        cancelled = True
                        break
                    composer.process(frame, index)
                    if not frame.flags["C_CONTIGUOUS"]:
                        frame = np.ascontiguousarray(frame)
                    proc.stdin.write(frame.tobytes())
                    written += 1
                    if progress is not None and (written % 5 == 0 or written == total):
                        progress(written, total)
            except BrokenPipeError:
                pass
            finally:
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                except OSError:
                    pass

            if cancelled:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                self._remove_partial(job.output_path)
                raise RenderCancelled()

            code = proc.wait()
            if code != 0:
                errfile.seek(0)
                message = errfile.read().strip() or f"FFmpeg {code} kodu ile sonlandi."
                self._remove_partial(job.output_path)
                raise RenderError(message[-2000:])

        if progress is not None:
            progress(written, total or written)
        return written

    def _write_with_opencv(
        self,
        source: VideoSource,
        composer: FrameComposer,
        job: RenderJob,
        info: VideoInfo,
        progress: ProgressCallback | None,
        should_cancel: CancelCallback | None,
    ) -> int:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(job.output_path, fourcc, info.fps, (info.width, info.height))
        if not writer.isOpened():
            raise RenderError(f"Cikti dosyasi yazilamadi: {job.output_path}")

        total = info.frame_count
        written = 0
        try:
            for index, frame in source.iter_frames():
                if should_cancel is not None and should_cancel():
                    writer.release()
                    self._remove_partial(job.output_path)
                    raise RenderCancelled()
                writer.write(composer.process(frame, index))
                written += 1
                if progress is not None and (written % 5 == 0 or written == total):
                    progress(written, total)
        finally:
            writer.release()

        if progress is not None:
            progress(written, total or written)
        return written

    @staticmethod
    def _remove_partial(path: str) -> None:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
