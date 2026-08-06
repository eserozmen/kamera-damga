"""Render islerini arayuzu dondurmadan calistiran arka plan is parcacigi."""

from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from ..core.renderer import RenderCancelled, RenderError, RenderJob, Renderer


class RenderWorker(QThread):
    """Verilen isleri sirayla isler; her adimda ilerleme bildirir."""

    job_started = Signal(int, str)              # sira, dosya adi
    job_progress = Signal(int, int, int, float)  # sira, islenen, toplam, kalan saniye
    job_finished = Signal(int, str, list)        # sira, cikti yolu, uyarilar
    job_failed = Signal(int, str)                # sira, hata mesaji
    job_cancelled = Signal(int)
    queue_finished = Signal(int, int)            # basarili, basarisiz

    def __init__(self, jobs: list[RenderJob], parent=None):
        super().__init__(parent)
        self._jobs = jobs
        self._cancel = False
        self._renderer = Renderer()

    def cancel(self) -> None:
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:
        succeeded = failed = 0

        for index, job in enumerate(self._jobs):
            if self._cancel:
                self.job_cancelled.emit(index)
                continue

            self.job_started.emit(index, job.input_path)
            started = time.monotonic()

            def progress(current: int, total: int, _index=index, _started=started) -> None:
                elapsed = time.monotonic() - _started
                remaining = 0.0
                if current > 0 and total > 0:
                    remaining = max(0.0, elapsed / current * (total - current))
                self.job_progress.emit(_index, current, total, remaining)

            try:
                result = self._renderer.run(job, progress=progress, should_cancel=self.is_cancelled)
            except RenderCancelled:
                self.job_cancelled.emit(index)
                continue
            except (RenderError, OSError, ValueError) as exc:
                failed += 1
                self.job_failed.emit(index, str(exc))
                continue
            except Exception as exc:  # arayuzun cokmemesi icin son savunma
                failed += 1
                self.job_failed.emit(index, f"Beklenmeyen hata: {exc}")
                continue

            succeeded += 1
            warnings = list(result.warnings)
            if not result.audio_kept and not warnings:
                warnings.append("Ses aktarilmadi.")
            self.job_finished.emit(index, result.output_path, warnings)

        self.queue_finished.emit(succeeded, failed)
