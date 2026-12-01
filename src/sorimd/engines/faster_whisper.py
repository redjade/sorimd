"""faster-whisper (CTranslate2 + PyAV + Silero VAD) local STT engine."""

from __future__ import annotations

from pathlib import Path
import time

import ctranslate2
from faster_whisper import WhisperModel

from sorimd.audio import decode_to_float32_16k_mono
from sorimd.doctor import default_cpu_threads
from sorimd.engines.base import (
    OfflineModelMissingError,
    ProgressCallback,
    TranscribeConfig,
)
from sorimd.models import Segment, TranscriptResult, is_model_cached


class FasterWhisperEngine:
    """Local offline CTranslate2 Whisper engine tuned for Korean & 16GB RAM PCs."""

    name = "faster-whisper"

    def __init__(self, config: TranscribeConfig) -> None:
        self.config = config
        self._model: WhisperModel | None = None
        self._resolved_device: str = config.device
        self._resolved_compute_type: str = config.compute_type

    def _resolve_runtime(self) -> tuple[str, str, int]:
        device = self.config.device
        if device == "auto":
            try:
                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"

        compute_type = self.config.compute_type
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        threads = self.config.cpu_threads
        if threads <= 0:
            threads = default_cpu_threads()

        return device, compute_type, threads

    def _ensure_model(self) -> WhisperModel:
        if self._model is not None:
            return self._model

        if self.config.offline and not is_model_cached(
            self.config.model, cache_dir=self.config.cache_dir
        ):
            raise OfflineModelMissingError(
                f"Model '{self.config.model}' is not in the local cache (offline mode is default). "
                f"Run 'sorimd setup-vulkan' (AMD/Intel GPU), 'sorimd models pull {self.config.model}' (CPU), "
                "or pass '--online' to allow automatic download."
            )

        device, compute_type, threads = self._resolve_runtime()
        self._resolved_device = device
        self._resolved_compute_type = compute_type

        self._model = WhisperModel(
            self.config.model,
            device=device,
            compute_type=compute_type,
            cpu_threads=threads,
            download_root=str(self.config.cache_dir) if self.config.cache_dir else None,
            local_files_only=self.config.offline,
        )
        return self._model

    def transcribe(
        self,
        audio_path: Path,
        on_progress: ProgressCallback | None = None,
    ) -> TranscriptResult:
        resolved = audio_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        model = self._ensure_model()
        started = time.perf_counter()
        audio_array = decode_to_float32_16k_mono(resolved)

        vad_params = (
            {
                "min_silence_duration_ms": self.config.vad_min_silence_ms,
                "speech_pad_ms": self.config.vad_speech_pad_ms,
            }
            if self.config.vad_filter
            else None
        )

        raw_segments, info = model.transcribe(
            audio_array,
            language=self.config.language,
            task="transcribe",
            beam_size=self.config.beam_size,
            vad_filter=self.config.vad_filter,
            vad_parameters=vad_params,
            condition_on_previous_text=self.config.condition_on_previous_text,
            initial_prompt=self.config.initial_prompt,
            hotwords=self.config.hotwords,
        )

        duration = float(getattr(info, "duration", 0.0) or 0.0)
        segments: list[Segment] = []
        prev_end = 0.0

        for idx, raw in enumerate(raw_segments, start=1):
            text = (raw.text or "").strip()
            if not text:
                continue
            start = float(raw.start)
            end = float(raw.end)
            gap = max(0.0, start - prev_end) if segments else 0.0
            prev_end = max(prev_end, end)

            segments.append(
                Segment(
                    id=idx,
                    start=round(start, 3),
                    end=round(end, 3),
                    text=text,
                    gap_from_prev=round(gap, 3),
                    avg_logprob=(
                        round(float(raw.avg_logprob), 4)
                        if getattr(raw, "avg_logprob", None) is not None
                        else None
                    ),
                    no_speech_prob=(
                        round(float(raw.no_speech_prob), 4)
                        if getattr(raw, "no_speech_prob", None) is not None
                        else None
                    ),
                )
            )
            if on_progress is not None:
                on_progress(end, duration, len(segments))

        elapsed = time.perf_counter() - started
        warnings: list[str] = []
        if not segments and duration > 0:
            warnings.append(
                "No speech segments were detected. Try '--no-vad' or verify the recording volume."
            )

        return TranscriptResult(
            source_path=resolved,
            duration_seconds=duration,
            language=self.config.language or "auto",
            detected_language=str(getattr(info, "language", self.config.language or "unknown")),
            language_probability=float(getattr(info, "language_probability", 1.0) or 0.0),
            engine=self.name,
            model=self.config.model,
            compute_type=self._resolved_compute_type,
            device=self._resolved_device,
            vad_enabled=self.config.vad_filter,
            elapsed_seconds=elapsed,
            segments=segments,
            warnings=warnings,
        )
