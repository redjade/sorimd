"""Data structures and local model catalog / cache utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from faster_whisper.utils import _MODELS as FASTER_WHISPER_MODELS
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
import psutil

from sorimd.vulkan import get_sorimd_home

SUPPORTED_AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".m4a",
    ".mp3",
    ".wav",
    ".flac",
    ".ogg",
    ".mp4",
    ".webm",
    ".aac",
    ".wma",
)

DEFAULT_MODEL = "cohere-2"
LEGACY_WHISPER_DEFAULT_MODEL = "large-v3-turbo"

COHERE_ADAPTIVE_ALIAS = "cohere-2"
COHERE_HIGH_QUALITY_ALIAS = "cohere-2-q8_0"
COHERE_LOW_MEM_ALIAS = "cohere-2-q5_k"
COHERE_NANO_ALIAS = "cohere-2-nano"

# Live RAM thresholds for adaptive 'cohere-2' selection right before execution:
# - Q8_0 uses ~4.4GB Peak RSS; Q5_K uses ~2.9GB Peak RSS.
# - Switch to Q5_K when available RAM < 6.5GB, or on 16GB-class machines with < 8.0GB available.
COHERE_Q8_MIN_AVAIL_RAM_GB = 6.5
COHERE_16GB_CLASS_MAX_TOTAL_GB = 17.0
COHERE_16GB_Q8_MIN_AVAIL_RAM_GB = 8.0

MODEL_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata for a recommended local Whisper model."""

    name: str
    repo_id: str
    approx_download_mb: int
    approx_ram_int8_gb: float
    korean_quality: str
    cpu_speed_note: str
    recommended_for: str


RECOMMENDED_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="large-v3-turbo",
        repo_id=FASTER_WHISPER_MODELS["large-v3-turbo"],
        approx_download_mb=1600,
        approx_ram_int8_gb=1.8,
        korean_quality="high",
        cpu_speed_note="~0.25x-0.5x realtime (1h audio -> ~15-30m on modern Intel/AMD CPU)",
        recommended_for="Default best balance for 1-2h Korean meetings & lectures on 16GB RAM",
    ),
    ModelSpec(
        name="large-v3",
        repo_id=FASTER_WHISPER_MODELS["large-v3"],
        approx_download_mb=3000,
        approx_ram_int8_gb=3.2,
        korean_quality="highest",
        cpu_speed_note="~0.1x-0.2x realtime (slow on CPU; use only when max accuracy is critical)",
        recommended_for="Maximum Korean accuracy when runtime is not urgent",
    ),
    ModelSpec(
        name="medium",
        repo_id=FASTER_WHISPER_MODELS["medium"],
        approx_download_mb=1500,
        approx_ram_int8_gb=1.6,
        korean_quality="good",
        cpu_speed_note="~0.3x-0.6x realtime",
        recommended_for="Fallback if large-v3-turbo feels heavy",
    ),
    ModelSpec(
        name="small",
        repo_id=FASTER_WHISPER_MODELS["small"],
        approx_download_mb=480,
        approx_ram_int8_gb=0.9,
        korean_quality="moderate",
        cpu_speed_note="~0.8x-1.5x realtime (fast draft)",
        recommended_for="Quick rough draft or low-spec laptops",
    ),
    ModelSpec(
        name="tiny",
        repo_id=FASTER_WHISPER_MODELS["tiny"],
        approx_download_mb=75,
        approx_ram_int8_gb=0.4,
        korean_quality="basic",
        cpu_speed_note="very fast (smoke tests only)",
        recommended_for="Pipeline smoke testing only (not recommended for Korean meetings)",
    ),
)


@dataclass(slots=True)
class AudioInfo:
    """Probed audio file metadata."""

    path: Path
    size_bytes: int
    duration_seconds: float
    codec: str
    sample_rate: int
    channels: int
    bit_rate: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / (1024 * 1024), 2),
            "duration_seconds": round(self.duration_seconds, 2),
            "duration_hms": format_hms(self.duration_seconds),
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_rate": self.bit_rate,
        }


@dataclass(slots=True)
class Segment:
    """A single speech segment produced by an STT engine."""

    id: int
    start: float
    end: float
    text: str
    gap_from_prev: float = 0.0
    avg_logprob: float | None = None
    no_speech_prob: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TranscriptResult:
    """Engine-agnostic output of transcribing a single audio file."""

    source_path: Path
    duration_seconds: float
    language: str
    detected_language: str
    language_probability: float
    engine: str
    model: str
    compute_type: str
    device: str
    vad_enabled: bool
    elapsed_seconds: float
    segments: list[Segment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(seg.text) for seg in self.segments)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_path.name,
            "source_path": str(self.source_path),
            "duration_seconds": round(self.duration_seconds, 2),
            "duration_hms": format_hms(self.duration_seconds),
            "language": self.language,
            "detected_language": self.detected_language,
            "language_probability": round(self.language_probability, 4),
            "engine": self.engine,
            "model": self.model,
            "compute_type": self.compute_type,
            "device": self.device,
            "vad_enabled": self.vad_enabled,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "realtime_factor": (
                round(self.elapsed_seconds / self.duration_seconds, 3)
                if self.duration_seconds > 0
                else 0.0
            ),
            "segment_count": len(self.segments),
            "char_count": self.char_count,
            "warnings": list(self.warnings),
        }


def format_hms(seconds: float) -> str:
    """Format non-negative seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def resolve_repo_id(model_name: str) -> str | None:
    """Resolve a known faster-whisper model alias to its Hugging Face repo ID."""
    if Path(model_name).exists():
        return None
    if model_name in FASTER_WHISPER_MODELS:
        return FASTER_WHISPER_MODELS[model_name]
    if "/" in model_name:
        return model_name
    return None


def is_model_cached(model_name: str, cache_dir: Path | None = None) -> bool:
    """Return True if the model exists locally as a path or inside the HF cache."""
    if Path(model_name).exists():
        return True
    repo_id = resolve_repo_id(model_name)
    if not repo_id:
        return False
    try:
        snapshot_path = snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_dir) if cache_dir else None,
            allow_patterns=list(MODEL_ALLOW_PATTERNS),
            local_files_only=True,
        )
        return (Path(snapshot_path) / "model.bin").is_file()
    except Exception:
        return False


def pull_model(model_name: str, cache_dir: Path | None = None) -> Path:
    """Download a faster-whisper CTranslate2 model to the local cache for offline use."""
    repo_id = resolve_repo_id(model_name)
    if repo_id is None:
        local_path = Path(model_name)
        if local_path.exists():
            return local_path.resolve()
        known = ", ".join(m.name for m in RECOMMENDED_MODELS)
        raise ValueError(
            f"Unknown model '{model_name}'. Use a known name ({known}), "
            "a Hugging Face repo ID (owner/repo), or a local directory path."
        )

    downloaded = snapshot_download(
        repo_id=repo_id,
        cache_dir=str(cache_dir) if cache_dir else None,
        allow_patterns=list(MODEL_ALLOW_PATTERNS),
    )
    return Path(downloaded)


def list_model_status(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return status dicts for all recommended models."""
    rows: list[dict[str, Any]] = []
    for spec in RECOMMENDED_MODELS:
        rows.append(
            {
                "name": spec.name,
                "repo_id": spec.repo_id,
                "cached": is_model_cached(spec.name, cache_dir=cache_dir),
                "approx_download_mb": spec.approx_download_mb,
                "approx_ram_int8_gb": spec.approx_ram_int8_gb,
                "korean_quality": spec.korean_quality,
                "cpu_speed_note": spec.cpu_speed_note,
                "recommended_for": spec.recommended_for,
            }
        )
    return rows


def get_hf_cache_dir() -> Path:
    """Return the active Hugging Face Hub cache directory."""
    return Path(HF_HUB_CACHE)


# --- GGML (whisper.cpp / Vulkan) model catalog & cache ---

GGML_REPO_ID = "ggerganov/whisper.cpp"
GGML_VAD_REPO_ID = "ggml-org/whisper-vad"
GGML_VAD_FILENAME = "ggml-silero-v6.2.0.bin"

GGML_MODEL_FILES: dict[str, tuple[str, int, float, str]] = {
    # alias -> (filename, approx_mb, approx_vram_gb, note)
    "large-v3-turbo": (
        "ggml-large-v3-turbo-q8_0.bin",
        874,
        1.8,
        "Default Vulkan GPU model (8-bit quantized, high Korean accuracy, 3-4x faster on AMD/Intel iGPU)",
    ),
    "large-v3-turbo-q8_0": (
        "ggml-large-v3-turbo-q8_0.bin",
        874,
        1.8,
        "8-bit quantized large-v3-turbo",
    ),
    "large-v3-turbo-q5_0": (
        "ggml-large-v3-turbo-q5_0.bin",
        574,
        1.4,
        "5-bit quantized large-v3-turbo (smallest/fastest)",
    ),
    "large-v3-turbo-fp16": (
        "ggml-large-v3-turbo.bin",
        1620,
        2.5,
        "Full FP16 large-v3-turbo",
    ),
    "large-v3": (
        "ggml-large-v3-q5_0.bin",
        1080,
        2.4,
        "5-bit quantized large-v3 (highest Korean accuracy)",
    ),
    "medium": (
        "ggml-medium-q5_0.bin",
        539,
        1.3,
        "5-bit quantized medium",
    ),
    "small": (
        "ggml-small-q5_1.bin",
        190,
        0.7,
        "5-bit quantized small (fast draft)",
    ),
    "tiny": (
        "ggml-tiny.bin",
        75,
        0.3,
        "Tiny model (smoke testing only)",
    ),
}


def get_ggml_models_dir() -> Path:
    return get_sorimd_home() / "ggml-models"


def resolve_ggml_filename(model_name: str) -> str | None:
    if model_name in GGML_MODEL_FILES:
        return GGML_MODEL_FILES[model_name][0]
    if model_name.endswith(".bin") and "/" not in model_name and "\\" not in model_name:
        return model_name
    return None


def find_cached_ggml_model(model_name: str, cache_dir: Path | None = None) -> Path | None:
    """Return local path to a GGML .bin model if it exists on disk or in cache."""
    direct = Path(model_name).expanduser()
    if direct.is_file():
        return direct.resolve()

    filename = resolve_ggml_filename(model_name)
    if not filename:
        return None

    local_dir = (cache_dir or get_ggml_models_dir()).expanduser().resolve()
    direct_cached = local_dir / filename
    if direct_cached.is_file():
        return direct_cached

    try:
        found = hf_hub_download(
            repo_id=GGML_REPO_ID,
            filename=filename,
            local_dir=str(local_dir),
            local_files_only=True,
        )
        p = Path(found)
        return p.resolve() if p.is_file() else None
    except Exception:
        return None


def find_cached_ggml_vad_model(cache_dir: Path | None = None) -> Path | None:
    """Return local path to the cached Silero VAD GGML model if present."""
    local_dir = (cache_dir or get_ggml_models_dir()).expanduser().resolve()
    direct = local_dir / GGML_VAD_FILENAME
    if direct.is_file():
        return direct
    # Also accept any existing ggml-silero-*.bin in the cache dir
    if local_dir.is_dir():
        for cand in sorted(local_dir.glob("ggml-silero-*.bin"), reverse=True):
            if cand.is_file():
                return cand
    return None


def pull_ggml_model(
    model_name: str = LEGACY_WHISPER_DEFAULT_MODEL,
    cache_dir: Path | None = None,
    include_vad: bool = True,
) -> tuple[Path, Path | None]:
    """Download a GGML whisper.cpp model (and Silero VAD model) for offline Vulkan use."""
    filename = resolve_ggml_filename(model_name)
    if not filename:
        known = ", ".join(GGML_MODEL_FILES.keys())
        raise ValueError(
            f"Unknown GGML model '{model_name}'. Choose one of: {known} (or a .bin filename)."
        )

    local_dir = (cache_dir or get_ggml_models_dir()).expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)

    downloaded_model = Path(
        hf_hub_download(
            repo_id=GGML_REPO_ID,
            filename=filename,
            local_dir=str(local_dir),
        )
    ).resolve()

    vad_path: Path | None = None
    if include_vad:
        vad_path = Path(
            hf_hub_download(
                repo_id=GGML_VAD_REPO_ID,
                filename=GGML_VAD_FILENAME,
                local_dir=str(local_dir),
            )
        ).resolve()

    return downloaded_model, vad_path


def list_ggml_model_status(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return cache status for recommended whisper.cpp GGML models."""
    rows: list[dict[str, Any]] = []
    for alias in ("large-v3-turbo", "large-v3-turbo-q5_0", "large-v3", "medium", "small", "tiny"):
        filename, size_mb, vram_gb, note = GGML_MODEL_FILES[alias]
        cached_path = find_cached_ggml_model(alias, cache_dir=cache_dir)
        rows.append(
            {
                "name": alias,
                "filename": filename,
                "cached": cached_path is not None,
                "local_path": str(cached_path) if cached_path else None,
                "approx_download_mb": size_mb,
                "approx_vram_gb": vram_gb,
                "note": note,
            }
        )
    return rows


# --- CrispASR GGUF (Cohere Transcribe 2.0) model catalog & memory-aware selection ---


@dataclass(frozen=True, slots=True)
class CrispASRModelSpec:
    """Metadata for a CrispASR GGUF model (Cohere Transcribe 2.0 family)."""

    name: str
    repo_id: str
    filename: str
    backend: str
    approx_download_mb: int
    approx_ram_gb: float
    korean_quality: str
    speed_note: str
    note: str


CRISPASR_MODEL_SPECS: dict[str, CrispASRModelSpec] = {
    COHERE_ADAPTIVE_ALIAS: CrispASRModelSpec(
        name=COHERE_ADAPTIVE_ALIAS,
        repo_id="cstr/cohere-transcribe-2.0-GGUF",
        filename="cohere-transcribe-2-q8_0.gguf",
        backend="cohere_v2",
        approx_download_mb=2300,
        approx_ram_gb=4.4,
        korean_quality="highest",
        speed_note="~18-20x Vulkan iGPU / ~7-8x CPU",
        note="Default adaptive alias: prefers Q8_0, auto-switches to Q5_K on low available RAM",
    ),
    COHERE_HIGH_QUALITY_ALIAS: CrispASRModelSpec(
        name=COHERE_HIGH_QUALITY_ALIAS,
        repo_id="cstr/cohere-transcribe-2.0-GGUF",
        filename="cohere-transcribe-2-q8_0.gguf",
        backend="cohere_v2",
        approx_download_mb=2300,
        approx_ram_gb=4.4,
        korean_quality="highest",
        speed_note="~18x Vulkan iGPU / ~7x CPU",
        note="Cohere Transcribe 2 (2B Q8_0 — near-lossless FP32 parity, best Korean far-field accuracy)",
    ),
    COHERE_LOW_MEM_ALIAS: CrispASRModelSpec(
        name=COHERE_LOW_MEM_ALIAS,
        repo_id="cstr/cohere-transcribe-2.0-GGUF",
        filename="cohere-transcribe-2-q5_k.gguf",
        backend="cohere_v2",
        approx_download_mb=1500,
        approx_ram_gb=2.9,
        korean_quality="high+",
        speed_note="~20x Vulkan iGPU / ~8x CPU",
        note="Cohere Transcribe 2 (2B Q5_K — 16GB RAM low-memory option, ~1.5GB less RAM)",
    ),
    COHERE_NANO_ALIAS: CrispASRModelSpec(
        name=COHERE_NANO_ALIAS,
        repo_id="cstr/cohere-transcribe-2.0-nano-GGUF",
        filename="cohere-transcribe-2-nano-q8_0.gguf",
        backend="cohere_v2",
        approx_download_mb=504,
        approx_ram_gb=1.3,
        korean_quality="high",
        speed_note="~35x Vulkan iGPU / ~24x CPU",
        note="Cohere Transcribe 2 Nano (450M Q8_0 — ultra-fast & lightweight)",
    ),
}

CRISPASR_CATALOG_ORDER: tuple[str, ...] = (
    COHERE_ADAPTIVE_ALIAS,
    COHERE_HIGH_QUALITY_ALIAS,
    COHERE_LOW_MEM_ALIAS,
    COHERE_NANO_ALIAS,
)


@dataclass(frozen=True, slots=True)
class CrispASRModelSelection:
    """Result of memory-aware model resolution right before transcription."""

    requested_model: str
    selected_model: str
    preferred_model: str
    model_path: Path | None
    auto_switched: bool
    reason: str
    warning: str | None = None
    total_ram_gb: float = 0.0
    available_ram_gb: float = 0.0


def get_gguf_models_dir() -> Path:
    """Return managed cache folder for CrispASR GGUF models."""
    return get_sorimd_home() / "gguf-models"


def is_crispasr_model(model_name: str) -> bool:
    """Return True if `model_name` refers to a known CrispASR alias or local .gguf path."""
    cleaned = model_name.strip()
    if cleaned in CRISPASR_MODEL_SPECS:
        return True
    return cleaned.lower().endswith(".gguf")


def resolve_crispasr_spec(model_name: str) -> CrispASRModelSpec | None:
    return CRISPASR_MODEL_SPECS.get(model_name.strip())


def _sample_ram_gb(
    total_ram_gb: float | None = None,
    available_ram_gb: float | None = None,
) -> tuple[float, float]:
    if total_ram_gb is not None and available_ram_gb is not None:
        return float(total_ram_gb), float(available_ram_gb)
    vm = psutil.virtual_memory()
    tot = float(total_ram_gb) if total_ram_gb is not None else (vm.total / (1024**3))
    avail = float(available_ram_gb) if available_ram_gb is not None else (vm.available / (1024**3))
    return round(tot, 2), round(avail, 2)


def choose_preferred_cohere_variant(
    *,
    total_ram_gb: float | None = None,
    available_ram_gb: float | None = None,
) -> tuple[str, str, float, float]:
    """Pick 'cohere-2-q8_0' or 'cohere-2-q5_k' based on live system RAM right before run."""
    tot, avail = _sample_ram_gb(total_ram_gb, available_ram_gb)
    low_mem = (avail < COHERE_Q8_MIN_AVAIL_RAM_GB) or (
        tot <= COHERE_16GB_CLASS_MAX_TOTAL_GB and avail < COHERE_16GB_Q8_MIN_AVAIL_RAM_GB
    )
    if low_mem:
        return (
            COHERE_LOW_MEM_ALIAS,
            f"가용 RAM {avail:.1f}GB / 전체 {tot:.1f}GB -> 저메모리 {COHERE_LOW_MEM_ALIAS} 우선 선택",
            tot,
            avail,
        )
    return (
        COHERE_HIGH_QUALITY_ALIAS,
        f"가용 RAM {avail:.1f}GB / 전체 {tot:.1f}GB -> 고품질 {COHERE_HIGH_QUALITY_ALIAS} 우선 선택",
        tot,
        avail,
    )


def find_cached_crispasr_model(
    model_name: str,
    cache_dir: Path | None = None,
) -> Path | None:
    """Return local path to a CrispASR GGUF file if it exists on disk or in cache."""
    direct = Path(model_name).expanduser()
    if direct.is_file():
        return direct.resolve()

    spec = resolve_crispasr_spec(model_name)
    if spec is None:
        if model_name.lower().endswith(".gguf") and "/" not in model_name and "\\" not in model_name:
            local_dir = (cache_dir or get_gguf_models_dir()).expanduser().resolve()
            cand = local_dir / model_name
            return cand.resolve() if cand.is_file() else None
        return None

    local_dir = (cache_dir or get_gguf_models_dir()).expanduser().resolve()
    direct_cached = local_dir / spec.filename
    if direct_cached.is_file():
        return direct_cached.resolve()

    try:
        found = hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.filename,
            local_dir=str(local_dir),
            local_files_only=True,
        )
        p = Path(found)
        return p.resolve() if p.is_file() else None
    except Exception:
        return None


def resolve_crispasr_model_for_run(
    requested_model: str,
    *,
    cache_dir: Path | None = None,
    offline: bool = True,
    total_ram_gb: float | None = None,
    available_ram_gb: float | None = None,
) -> CrispASRModelSelection:
    """Inspect live RAM right before execution and resolve the best CrispASR GGUF model.

    - If `requested_model == 'cohere-2'`, dynamically chooses between `cohere-2-q8_0`
      and `cohere-2-q5_k` based on current available/total RAM.
    - In offline mode, falls back to the sibling quantization if only one is cached
      (emitting a clear warning instead of failing unnecessarily).
    - If the user explicitly requested a concrete variant (`cohere-2-q8_0`,
      `cohere-2-q5_k`, `cohere-2-nano`, or a `.gguf` path), honors it strictly.
    """
    tot, avail = _sample_ram_gb(total_ram_gb, available_ram_gb)
    cleaned = requested_model.strip()

    if cleaned != COHERE_ADAPTIVE_ALIAS:
        cached = find_cached_crispasr_model(cleaned, cache_dir=cache_dir)
        return CrispASRModelSelection(
            requested_model=cleaned,
            selected_model=cleaned,
            preferred_model=cleaned,
            model_path=cached,
            auto_switched=False,
            reason=f"명시 지정 모델 '{cleaned}' 사용",
            warning=None,
            total_ram_gb=tot,
            available_ram_gb=avail,
        )

    preferred, reason, tot, avail = choose_preferred_cohere_variant(
        total_ram_gb=tot,
        available_ram_gb=avail,
    )
    fallback = (
        COHERE_HIGH_QUALITY_ALIAS
        if preferred == COHERE_LOW_MEM_ALIAS
        else COHERE_LOW_MEM_ALIAS
    )

    preferred_path = find_cached_crispasr_model(preferred, cache_dir=cache_dir)
    if preferred_path is not None:
        switched = preferred != COHERE_HIGH_QUALITY_ALIAS
        return CrispASRModelSelection(
            requested_model=cleaned,
            selected_model=preferred,
            preferred_model=preferred,
            model_path=preferred_path,
            auto_switched=switched,
            reason=reason,
            warning=None,
            total_ram_gb=tot,
            available_ram_gb=avail,
        )

    # Preferred variant is not cached locally yet
    if offline:
        fallback_path = find_cached_crispasr_model(fallback, cache_dir=cache_dir)
        if fallback_path is not None:
            if preferred == COHERE_LOW_MEM_ALIAS:
                warn = (
                    f"가용 RAM이 부족해({avail:.1f}GB) 저메모리 '{COHERE_LOW_MEM_ALIAS}'를 권장하지만 "
                    f"로컬 캐시에 없어 '{COHERE_HIGH_QUALITY_ALIAS}'로 실행합니다. "
                    f"저메모리 모델 추가: 'sorimd models pull {COHERE_LOW_MEM_ALIAS}'"
                )
            else:
                warn = (
                    f"'{COHERE_HIGH_QUALITY_ALIAS}'가 로컬 캐시에 없어 캐시된 '{COHERE_LOW_MEM_ALIAS}'로 실행합니다. "
                    f"고품질 모델 추가: 'sorimd models pull {COHERE_HIGH_QUALITY_ALIAS}'"
                )
            return CrispASRModelSelection(
                requested_model=cleaned,
                selected_model=fallback,
                preferred_model=preferred,
                model_path=fallback_path,
                auto_switched=True,
                reason=f"{reason} (캐시 폴백 -> {fallback})",
                warning=warn,
                total_ram_gb=tot,
                available_ram_gb=avail,
            )

    # Neither cached (offline -> caller raises OfflineModelMissingError; online -> downloads preferred)
    return CrispASRModelSelection(
        requested_model=cleaned,
        selected_model=preferred,
        preferred_model=preferred,
        model_path=None,
        auto_switched=(preferred != COHERE_HIGH_QUALITY_ALIAS),
        reason=reason,
        warning=None,
        total_ram_gb=tot,
        available_ram_gb=avail,
    )


def pull_crispasr_model(
    model_name: str = DEFAULT_MODEL,
    cache_dir: Path | None = None,
    *,
    total_ram_gb: float | None = None,
    available_ram_gb: float | None = None,
) -> tuple[str, Path]:
    """Download a CrispASR GGUF model to the local cache for offline use.

    When `model_name == 'cohere-2'`, picks Q8_0 vs Q5_K based on system RAM.
    Returns `(resolved_alias, downloaded_path)`.
    """
    cleaned = model_name.strip()
    if cleaned == COHERE_ADAPTIVE_ALIAS:
        resolved_alias, _, _, _ = choose_preferred_cohere_variant(
            total_ram_gb=total_ram_gb,
            available_ram_gb=available_ram_gb,
        )
    else:
        resolved_alias = cleaned

    spec = resolve_crispasr_spec(resolved_alias)
    if spec is None:
        known = ", ".join(CRISPASR_CATALOG_ORDER)
        raise ValueError(
            f"Unknown CrispASR model '{model_name}'. Choose one of: {known}."
        )

    local_dir = (cache_dir or get_gguf_models_dir()).expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded = Path(
        hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.filename,
            local_dir=str(local_dir),
        )
    ).resolve()
    return resolved_alias, downloaded


def list_crispasr_model_status(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return cache status for recommended CrispASR (Cohere Transcribe 2.0) GGUF models."""
    rows: list[dict[str, Any]] = []
    for alias in (COHERE_HIGH_QUALITY_ALIAS, COHERE_LOW_MEM_ALIAS, COHERE_NANO_ALIAS):
        spec = CRISPASR_MODEL_SPECS[alias]
        cached_path = find_cached_crispasr_model(alias, cache_dir=cache_dir)
        rows.append(
            {
                "name": spec.name,
                "repo_id": spec.repo_id,
                "filename": spec.filename,
                "backend": spec.backend,
                "cached": cached_path is not None,
                "local_path": str(cached_path) if cached_path else None,
                "approx_download_mb": spec.approx_download_mb,
                "approx_ram_gb": spec.approx_ram_gb,
                "korean_quality": spec.korean_quality,
                "speed_note": spec.speed_note,
                "note": spec.note,
            }
        )
    return rows
