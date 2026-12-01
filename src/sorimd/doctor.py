"""Environment diagnostics for local Windows 11 / Intel & AMD / 16GB RAM STT."""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Any

import av
import ctranslate2
import psutil

from sorimd.models import (
    DEFAULT_MODEL,
    find_cached_ggml_model,
    find_cached_ggml_vad_model,
    get_ggml_models_dir,
    get_hf_cache_dir,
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
    """Inspect local hardware, Vulkan GPUs, packages, and cached models."""
    vm = psutil.virtual_memory()
    total_ram_gb = round(vm.total / (1024**3), 1)
    avail_ram_gb = round(vm.available / (1024**3), 1)

    cuda_count = 0
    try:
        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_count = 0

    vulkan_devices = detect_vulkan_devices()
    models = list_model_status(cache_dir=cache_dir)
    default_cached = any(m["name"] == DEFAULT_MODEL and m["cached"] for m in models)

    whisper_cpp_path = find_whisper_cpp_binary()
    whisper_cpp_bin = str(whisper_cpp_path) if whisper_cpp_path else None
    whisper_cpp_vulkan = bool(whisper_cpp_path and is_vulkan_binary(whisper_cpp_path))
    ggml_default_path = find_cached_ggml_model(DEFAULT_MODEL)
    ggml_vad_path = find_cached_ggml_vad_model()
    ggml_models = list_ggml_model_status()
    vulkan_offline_ready = bool(whisper_cpp_path and ggml_default_path)

    recommendations: list[str] = []
    if total_ram_gb < 12.0:
        recommendations.append(
            f"Detected {total_ram_gb}GB RAM. Consider '--model small' or '--model medium' with '--compute-type int8'."
        )
    else:
        recommendations.append(
            f"Detected {total_ram_gb}GB RAM (available {avail_ram_gb}GB). "
            "'large-v3-turbo' fits comfortably (~1.8GB RAM/VRAM)."
        )

    if vulkan_devices and not whisper_cpp_vulkan:
        gpu_names = ", ".join(d.name for d in vulkan_devices)
        recommendations.append(
            f"Vulkan GPU detected ({gpu_names})! Run 'sorimd setup-vulkan' to install "
            "portable AMD/Intel Vulkan GPU acceleration (3-4x faster than CPU)."
        )
    elif vulkan_devices and whisper_cpp_vulkan and not ggml_default_path:
        recommendations.append(
            f"Vulkan whisper-cli is ready, but GGML model '{DEFAULT_MODEL}' is not downloaded yet. "
            f"Run 'sorimd models pull {DEFAULT_MODEL} --engine whisper-cpp'."
        )
    elif vulkan_devices and vulkan_offline_ready:
        gpu_names = ", ".join(d.name for d in vulkan_devices)
        recommendations.append(
            f"Vulkan GPU acceleration is READY ({gpu_names}). "
            "'sorimd transcribe <file.m4a>' automatically uses whisper-cpp offline (3-4x faster than CPU)."
        )

    if not default_cached:
        recommendations.append(
            f"faster-whisper model '{DEFAULT_MODEL}' is not cached yet. "
            f"Run 'sorimd models pull {DEFAULT_MODEL}' once if you plan to use CPU fallback."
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
            "faster-whisper": {
                "ready": True,
                "default_device": "cuda" if cuda_count > 0 else "cpu",
                "default_compute_type": "float16" if cuda_count > 0 else "int8",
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
        },
        "cache": {
            "hf_cache_dir": str(cache_dir or get_hf_cache_dir()),
            "default_model": DEFAULT_MODEL,
            "default_model_cached": default_cached,
            "offline_ready": default_cached or vulkan_offline_ready,
            "models": models,
            "ggml_models": ggml_models,
        },
        "recommendations": recommendations,
    }
