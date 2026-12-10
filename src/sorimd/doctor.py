"""Environment diagnostics for local Windows 11 / Intel & AMD / 16GB RAM STT."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path
from typing import Any

import av
import ctranslate2
import psutil

from sorimd.crispasr_runtime import find_crispasr_library, is_crispasr_vulkan
from sorimd.models import (
    COHERE_HIGH_QUALITY_ALIAS,
    COHERE_LOW_MEM_ALIAS,
    DEFAULT_MODEL,
    LEGACY_WHISPER_DEFAULT_MODEL,
    choose_preferred_cohere_variant,
    find_cached_crispasr_model,
    find_cached_ggml_model,
    find_cached_ggml_vad_model,
    get_ggml_models_dir,
    get_gguf_models_dir,
    get_hf_cache_dir,
    list_crispasr_model_status,
    list_ggml_model_status,
    list_model_status,
)
from sorimd.vulkan import (
    detect_vulkan_devices,
    find_whisper_cpp_binary,
    is_vulkan_binary,
)


def default_cpu_threads() -> int:
    """Pick a safe CPU thread count for Intel/AMD laptops without oversubscribing."""
    physical = psutil.cpu_count(logical=False)
    logical = psutil.cpu_count(logical=True) or 4
    if physical and physical > 0:
        return max(1, min(physical, 8))
    return max(1, min(logical // 2, 8))


def detect_whisper_cpp_bin() -> str | None:
    """Detect a whisper-cli binary via env var, managed Vulkan cache, or PATH."""
    found = find_whisper_cpp_binary()
    return str(found) if found else None


def collect_diagnostics(cache_dir: Path | None = None) -> dict[str, Any]:
    """Inspect local hardware, Vulkan GPUs, packages, engines, and offline cache."""
    vm = psutil.virtual_memory()
    total_ram_gb = round(vm.total / (1024**3), 1)
    avail_ram_gb = round(vm.available / (1024**3), 1)

    cuda_count = 0
    try:
        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_count = 0

    vulkan_devices = detect_vulkan_devices()

    # 1) CrispASR (Cohere Transcribe 2.0 — default engine)
    crispasr_lib_path = find_crispasr_library()
    crispasr_lib = str(crispasr_lib_path) if crispasr_lib_path else None
    crispasr_vulkan = bool(crispasr_lib_path and is_crispasr_vulkan(crispasr_lib_path))
    gguf_models = list_crispasr_model_status(cache_dir=cache_dir)
    preferred_cohere, cohere_ram_reason, _, _ = choose_preferred_cohere_variant(
        total_ram_gb=total_ram_gb,
        available_ram_gb=avail_ram_gb,
    )
    q8_cached = find_cached_crispasr_model(COHERE_HIGH_QUALITY_ALIAS, cache_dir=cache_dir) is not None
    q5_cached = find_cached_crispasr_model(COHERE_LOW_MEM_ALIAS, cache_dir=cache_dir) is not None
    cohere_any_2b_cached = q8_cached or q5_cached
    crispasr_offline_ready = bool(crispasr_lib_path and cohere_any_2b_cached)

    # 2) Legacy faster-whisper & whisper-cpp
    models = list_model_status(cache_dir=cache_dir)
    whisper_default_cached = any(
        m["name"] == LEGACY_WHISPER_DEFAULT_MODEL and m["cached"] for m in models
    )

    whisper_cpp_path = find_whisper_cpp_binary()
    whisper_cpp_bin = str(whisper_cpp_path) if whisper_cpp_path else None
    whisper_cpp_vulkan = bool(whisper_cpp_path and is_vulkan_binary(whisper_cpp_path))
    ggml_default_path = find_cached_ggml_model(LEGACY_WHISPER_DEFAULT_MODEL)
    ggml_vad_path = find_cached_ggml_vad_model()
    ggml_models = list_ggml_model_status()
    vulkan_offline_ready = bool(whisper_cpp_path and ggml_default_path)

    recommendations: list[str] = []
    if total_ram_gb < 12.0:
        recommendations.append(
            f"Detected {total_ram_gb}GB RAM (available {avail_ram_gb}GB). "
            "Consider '--model cohere-2-nano' (~1.3GB RAM, 24-35x realtime) or 'cohere-2-q5_k' (~2.9GB RAM)."
        )
    else:
        recommendations.append(
            f"Detected {total_ram_gb}GB RAM (available {avail_ram_gb}GB). "
            f"Default 'cohere-2' currently prefers '{preferred_cohere}' ({cohere_ram_reason})."
        )

    if not crispasr_lib_path:
        gpu_note = (
            f"Vulkan GPU detected ({', '.join(d.name for d in vulkan_devices)}) — "
            "will install Vulkan GPU build (18-35x realtime)."
            if vulkan_devices
            else "No Vulkan GPU detected — will install CPU build (7-24x realtime)."
        )
        recommendations.append(
            f"Default engine 'crispasr' (Cohere Transcribe 2.0) is not installed yet. "
            f"Run 'sorimd setup-crispasr' once ({gpu_note})"
        )
    elif not cohere_any_2b_cached:
        recommendations.append(
            f"CrispASR runtime is ready, but Cohere 2 model is not cached yet. "
            f"Run 'sorimd models pull {preferred_cohere}'."
        )
    else:
        mode_str = (
            f"Vulkan GPU ({', '.join(d.name for d in vulkan_devices)})"
            if crispasr_vulkan and vulkan_devices
            else ("Vulkan GPU" if crispasr_vulkan else "CPU")
        )
        cached_list = [
            name
            for name, ok in ((COHERE_HIGH_QUALITY_ALIAS, q8_cached), (COHERE_LOW_MEM_ALIAS, q5_cached))
            if ok
        ]
        recommendations.append(
            f"Default Cohere Transcribe 2 (crispasr / {mode_str}) is READY offline "
            f"(cached: {', '.join(cached_list)}). Run 'sorimd transcribe <file.m4a>'."
        )
        if q8_cached and not q5_cached:
            recommendations.append(
                f"Optional: run 'sorimd models pull {COHERE_LOW_MEM_ALIAS}' (~1.5GB) so 'cohere-2' can "
                "auto-switch to Q5_K offline whenever available RAM gets tight."
            )

    return {
        "ok": True,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "hardware": {
            "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "recommended_threads": default_cpu_threads(),
            "total_ram_gb": total_ram_gb,
            "available_ram_gb": avail_ram_gb,
            "ram_16gb_class_ok": total_ram_gb >= 14.0,
            "cuda_devices": cuda_count,
            "vulkan_devices": [d.to_dict() for d in vulkan_devices],
        },
        "dependencies": {
            "pyav_version": av.__version__,
            "m4a_decode_ready": True,
            "ctranslate2_version": ctranslate2.__version__,
            "system_ffmpeg": shutil.which("ffmpeg"),
        },
        "engines": {
            "crispasr": {
                "ready": crispasr_lib is not None,
                "vulkan_enabled": crispasr_vulkan,
                "library": crispasr_lib,
                "gguf_models_dir": str(get_gguf_models_dir()),
                "preferred_model_now": preferred_cohere,
                "q8_0_cached": q8_cached,
                "q5_k_cached": q5_cached,
                "default_model_cached": cohere_any_2b_cached,
                "offline_ready": crispasr_offline_ready,
            },
            "whisper-cpp": {
                "ready": whisper_cpp_bin is not None,
                "vulkan_enabled": whisper_cpp_vulkan,
                "binary": whisper_cpp_bin,
                "ggml_models_dir": str(get_ggml_models_dir()),
                "default_model_cached": ggml_default_path is not None,
                "vad_model_cached": ggml_vad_path is not None,
                "offline_ready": vulkan_offline_ready,
            },
            "faster-whisper": {
                "ready": True,
                "default_device": "cuda" if cuda_count > 0 else "cpu",
                "default_compute_type": "float16" if cuda_count > 0 else "int8",
            },
        },
        "cache": {
            "hf_cache_dir": str(cache_dir or get_hf_cache_dir()),
            "default_model": DEFAULT_MODEL,
            "default_model_cached": cohere_any_2b_cached,
            "whisper_default_cached": whisper_default_cached,
            "offline_ready": crispasr_offline_ready or whisper_default_cached or vulkan_offline_ready,
            "gguf_models": gguf_models,
            "ggml_models": ggml_models,
            "models": models,
        },
        "recommendations": recommendations,
    }
