"""Pluggable STT engine interface and shared transcription configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from sorimd.models import DEFAULT_MODEL, TranscriptResult

ProgressCallback = Callable[[float, float, int], None]


class OfflineModelMissingError(RuntimeError):
    """Raised when --offline is enabled and the requested model is not cached locally."""


class EngineUnavailableError(RuntimeError):
    """Raised when a selected STT engine backend is not installed or configured."""


@dataclass(slots=True)
class TranscribeConfig:
    """Engine-agnostic configuration for transcribing audio files."""

    model: str = DEFAULT_MODEL
    language: str | None = "ko"  # None = auto-detect
    device: str = "cpu"  # "cpu", "cuda", "auto"
    compute_type: str = "int8"  # "int8", "float16", "float32", "auto"
    cpu_threads: int = 0  # 0 = engine auto
    beam_size: int = 5
    vad_filter: bool = True
    vad_min_silence_ms: int = 500
    vad_speech_pad_ms: int = 300
    condition_on_previous_text: bool = False
    initial_prompt: str | None = None
    hotwords: str | None = None
    offline: bool = True
    cache_dir: Path | None = None

    # Optional whisper.cpp specific settings
    whisper_cpp_bin: Path | None = None
    whisper_cpp_vad_model: Path | None = None
    whisper_cpp_no_gpu: bool = False

    # Optional CrispASR (Cohere Transcribe 2.0) settings
    crispasr_lib: Path | None = None
    crispasr_no_gpu: bool = False
    transcript_mode: str = "verbatim"  # "verbatim" or "clean"
    crispasr_hotwords_boost: float = 1.0


class STTEngine(Protocol):
    """Protocol implemented by every pluggable STT backend."""

    name: str

    def transcribe(
        self,
        audio_path: Path,
        on_progress: ProgressCallback | None = None,
    ) -> TranscriptResult:
        """Transcribe a single audio file and return structured segments."""
        ...
