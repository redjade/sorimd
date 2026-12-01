"""Registry of available STT engines and automatic Vulkan selection."""

from __future__ import annotations

from pathlib import Path

from sorimd.engines.base import STTEngine, TranscribeConfig
from sorimd.engines.faster_whisper import FasterWhisperEngine
from sorimd.engines.whisper_cpp import WhisperCppEngine
from sorimd.models import find_cached_ggml_model
from sorimd.vulkan import find_whisper_cpp_binary, is_vulkan_binary

AVAILABLE_ENGINES: tuple[str, ...] = ("faster-whisper", "whisper-cpp")
ENGINE_CHOICES: tuple[str, ...] = ("auto", *AVAILABLE_ENGINES)


def resolve_engine_name(
    requested: str,
    model: str,
    *,
    cache_dir: Path | None = None,
    whisper_cpp_bin: Path | None = None,
    no_gpu: bool = False,
) -> str:
    """Resolve 'auto' to 'whisper-cpp' when Vulkan runtime + GGML model are ready, else 'faster-whisper'."""
    normalized = requested.strip().lower()
    if normalized in AVAILABLE_ENGINES:
        return normalized
    if normalized != "auto":
        known = ", ".join(ENGINE_CHOICES)
        raise ValueError(f"Unknown engine '{requested}'. Supported engines: {known}")

    if not no_gpu:
        bin_path = find_whisper_cpp_binary(whisper_cpp_bin)
        if (
            bin_path is not None
            and is_vulkan_binary(bin_path)
            and find_cached_ggml_model(model, cache_dir=cache_dir) is not None
        ):
            return "whisper-cpp"
    return "faster-whisper"


def create_engine(engine_name: str, config: TranscribeConfig) -> STTEngine:
    """Instantiate an STT engine backend by name."""
    normalized = engine_name.strip().lower()
    if normalized == "faster-whisper":
        return FasterWhisperEngine(config)
    if normalized == "whisper-cpp":
        return WhisperCppEngine(config)
    known = ", ".join(AVAILABLE_ENGINES)
    raise ValueError(f"Unknown engine '{engine_name}'. Supported engines: {known}")


__all__ = [
    "AVAILABLE_ENGINES",
    "ENGINE_CHOICES",
    "FasterWhisperEngine",
    "STTEngine",
    "TranscribeConfig",
    "WhisperCppEngine",
    "create_engine",
    "resolve_engine_name",
]
