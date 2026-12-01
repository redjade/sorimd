"""Tests for Vulkan detection, GGML model resolution, and whisper-cpp CLI integration."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner
import pytest

from sorimd import cli as cli_module
from sorimd.engines import resolve_engine_name
from sorimd.engines.base import OfflineModelMissingError, TranscribeConfig
from sorimd.engines.whisper_cpp import WhisperCppEngine, _build_combined_prompt
from sorimd.models import resolve_ggml_filename
from sorimd.telemetry import ProgressTracker
from sorimd.vulkan import detect_vulkan_devices, is_vulkan_binary


def test_ggml_filename_resolution() -> None:
    assert resolve_ggml_filename("large-v3-turbo") == "ggml-large-v3-turbo-q8_0.bin"
    assert resolve_ggml_filename("large-v3-turbo-q5_0") == "ggml-large-v3-turbo-q5_0.bin"
    assert resolve_ggml_filename("custom.bin") == "custom.bin"
    assert resolve_ggml_filename("unknown-model") is None


def test_combined_prompt_merges_prompt_and_hotwords() -> None:
    merged = _build_combined_prompt("기술 회의", "Kubernetes, FastAPI")
    assert merged == "기술 회의 주요 용어: Kubernetes, FastAPI"
    assert _build_combined_prompt(None, None) is None


def test_whisper_cpp_eta_faster_than_cpu() -> None:
    cpu_est = ProgressTracker(3600.0, "large-v3-turbo", engine_name="faster-whisper").initial_estimate()
    vk_est = ProgressTracker(3600.0, "large-v3-turbo", engine_name="whisper-cpp").initial_estimate()
    assert vk_est.mid_seconds < cpu_est.mid_seconds * 0.5


def test_whisper_cpp_offline_missing_ggml_raises(tmp_path: Path) -> None:
    fake_exe = tmp_path / "whisper-cli.exe"
    fake_exe.write_bytes(b"exe")
    (tmp_path / "ggml-vulkan.dll").write_bytes(b"dll")
    assert is_vulkan_binary(fake_exe) is True

    engine = WhisperCppEngine(
        TranscribeConfig(
            model="large-v3-turbo",
            offline=True,
            cache_dir=tmp_path / "empty_cache",
            whisper_cpp_bin=fake_exe,
        )
    )
    with pytest.raises(OfflineModelMissingError):
        engine._resolve_model()


def test_setup_vulkan_help_and_detect_devices() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_module.cli, ["setup-vulkan", "--help"])
    assert res.exit_code == 0
    assert "SHA-256" in res.output
    assert "--skip-model" in res.output

    devices = detect_vulkan_devices()
    assert isinstance(devices, list)


def test_resolve_engine_name_auto_prefers_vulkan_when_ready(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "whisper-cli.exe"
    exe.write_bytes(b"exe")
    (bin_dir / "ggml-vulkan.dll").write_bytes(b"dll")

    ggml_dir = tmp_path / "models"
    ggml_dir.mkdir()
    (ggml_dir / "ggml-large-v3-turbo-q8_0.bin").write_bytes(b"ggml")

    # Ready -> auto picks whisper-cpp
    assert (
        resolve_engine_name(
            "auto", "large-v3-turbo", cache_dir=ggml_dir, whisper_cpp_bin=exe
        )
        == "whisper-cpp"
    )
    # --no-gpu -> auto falls back to faster-whisper
    assert (
        resolve_engine_name(
            "auto",
            "large-v3-turbo",
            cache_dir=ggml_dir,
            whisper_cpp_bin=exe,
            no_gpu=True,
        )
        == "faster-whisper"
    )
    # Missing GGML model -> auto falls back to faster-whisper
    assert (
        resolve_engine_name(
            "auto",
            "large-v3-turbo",
            cache_dir=tmp_path / "empty",
            whisper_cpp_bin=exe,
        )
        == "faster-whisper"
    )
    # Explicit override always respected
    assert resolve_engine_name("faster-whisper", "large-v3-turbo") == "faster-whisper"
    assert resolve_engine_name("whisper-cpp", "large-v3-turbo") == "whisper-cpp"
