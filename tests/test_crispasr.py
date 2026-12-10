"""Tests for CrispASR (Cohere Transcribe 2.0) engine, RAM-aware selection, chunking, and guards."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner
import numpy as np
import pytest

from sorimd import cli as cli_module
from sorimd.crispasr_runtime import find_crispasr_library, is_crispasr_vulkan
from sorimd.engines import resolve_engine_name
from sorimd.engines.base import OfflineModelMissingError, TranscribeConfig
from sorimd.engines.crispasr import (
    CrispASREngine,
    WordTiming,
    build_segments_from_words,
    sanitize_word_repetitions,
    split_pcm_quiet_chunks,
)
from sorimd.formatter import FormatOptions, render_markdown
from sorimd.models import (
    COHERE_HIGH_QUALITY_ALIAS,
    COHERE_LOW_MEM_ALIAS,
    TranscriptResult,
    choose_preferred_cohere_variant,
    is_crispasr_model,
    resolve_crispasr_model_for_run,
)
from sorimd.telemetry import ProgressTracker


def test_is_crispasr_model_detection() -> None:
    assert is_crispasr_model("cohere-2") is True
    assert is_crispasr_model("cohere-2-q8_0") is True
    assert is_crispasr_model("cohere-2-q5_k") is True
    assert is_crispasr_model("cohere-2-nano") is True
    assert is_crispasr_model("custom-model.gguf") is True
    assert is_crispasr_model("large-v3-turbo") is False
    assert is_crispasr_model("ggml-large-v3-turbo-q8_0.bin") is False


def test_resolve_engine_auto_routes_cohere_to_crispasr() -> None:
    assert resolve_engine_name("auto", "cohere-2") == "crispasr"
    assert resolve_engine_name("auto", "cohere-2-q5_k") == "crispasr"
    assert resolve_engine_name("auto", "cohere-2-nano") == "crispasr"
    assert resolve_engine_name("auto", "my.gguf") == "crispasr"
    assert resolve_engine_name("crispasr", "cohere-2") == "crispasr"


def test_memory_aware_cohere_variant_selection(tmp_path: Path) -> None:
    # 32GB PC with plenty of free RAM -> Q8_0
    pref, _, _, _ = choose_preferred_cohere_variant(total_ram_gb=32.0, available_ram_gb=16.0)
    assert pref == COHERE_HIGH_QUALITY_ALIAS

    # 32GB PC under heavy memory pressure (< 6.5GB free) -> Q5_K
    pref_tight, _, _, _ = choose_preferred_cohere_variant(total_ram_gb=32.0, available_ram_gb=5.2)
    assert pref_tight == COHERE_LOW_MEM_ALIAS

    # 16GB laptop with < 8GB available -> Q5_K
    pref_16_tight, _, _, _ = choose_preferred_cohere_variant(total_ram_gb=16.0, available_ram_gb=7.1)
    assert pref_16_tight == COHERE_LOW_MEM_ALIAS

    # 16GB laptop with generous >= 8GB available -> Q8_0
    pref_16_free, _, _, _ = choose_preferred_cohere_variant(total_ram_gb=16.0, available_ram_gb=9.5)
    assert pref_16_free == COHERE_HIGH_QUALITY_ALIAS

    # Cache both files and verify live switching right before execution
    q8_file = tmp_path / "cohere-transcribe-2-q8_0.gguf"
    q5_file = tmp_path / "cohere-transcribe-2-q5_k.gguf"
    q8_file.write_bytes(b"q8")
    q5_file.write_bytes(b"q5")

    sel_high = resolve_crispasr_model_for_run(
        "cohere-2", cache_dir=tmp_path, offline=True, total_ram_gb=32.0, available_ram_gb=14.0
    )
    assert sel_high.selected_model == COHERE_HIGH_QUALITY_ALIAS
    assert sel_high.model_path == q8_file.resolve()
    assert sel_high.auto_switched is False
    assert sel_high.warning is None

    sel_low = resolve_crispasr_model_for_run(
        "cohere-2", cache_dir=tmp_path, offline=True, total_ram_gb=16.0, available_ram_gb=5.5
    )
    assert sel_low.selected_model == COHERE_LOW_MEM_ALIAS
    assert sel_low.model_path == q5_file.resolve()
    assert sel_low.auto_switched is True
    assert sel_low.warning is None

    # Explicit pin ignores RAM switching
    sel_pin = resolve_crispasr_model_for_run(
        "cohere-2-q8_0", cache_dir=tmp_path, offline=True, total_ram_gb=16.0, available_ram_gb=4.0
    )
    assert sel_pin.selected_model == COHERE_HIGH_QUALITY_ALIAS
    assert sel_pin.auto_switched is False

    # Offline fallback with warning when only Q8_0 is cached under tight RAM
    q5_file.unlink()
    sel_fb = resolve_crispasr_model_for_run(
        "cohere-2", cache_dir=tmp_path, offline=True, total_ram_gb=16.0, available_ram_gb=5.0
    )
    assert sel_fb.selected_model == COHERE_HIGH_QUALITY_ALIAS
    assert sel_fb.model_path == q8_file.resolve()
    assert sel_fb.warning is not None
    assert "cohere-2-q5_k" in sel_fb.warning


def test_crispasr_offline_missing_model_raises(tmp_path: Path) -> None:
    lib_dir = tmp_path / "bin"
    lib_dir.mkdir()
    fake_dll = lib_dir / "crispasr.dll"
    fake_dll.write_bytes(b"dll")
    (lib_dir / "ggml-vulkan.dll").write_bytes(b"vk")

    assert find_crispasr_library(lib_dir) == fake_dll.resolve()
    assert is_crispasr_vulkan(fake_dll) is True

    engine = CrispASREngine(
        TranscribeConfig(
            model="cohere-2",
            offline=True,
            cache_dir=tmp_path / "empty_models",
            crispasr_lib=fake_dll,
        )
    )
    with pytest.raises(OfflineModelMissingError):
        engine._resolve_model_for_run()


def test_split_pcm_quiet_chunks_cuts_at_quiet_tail() -> None:
    sr = 16000
    # 50 seconds of loud tone, with a 0.4s silent dip at 32.0s - 32.4s (inside [30s, 35s] tail)
    pcm = np.full(50 * sr, 0.5, dtype=np.float32)
    pcm[int(32.0 * sr) : int(32.4 * sr)] = 0.0

    chunks = split_pcm_quiet_chunks(pcm, sample_rate=sr, max_chunk_sec=35.0, search_tail_sec=5.0)
    assert len(chunks) == 2
    assert chunks[0][0] == 0
    assert 32.0 * sr <= chunks[0][1] <= 32.4 * sr
    assert chunks[1] == (chunks[0][1], 50 * sr)


def test_sanitize_word_repetitions_trims_loops() -> None:
    words = [
        WordTiming("서버는", 1.0, 1.4),
        WordTiming("B300", 1.5, 1.9),
        *[WordTiming("수냉", 2.0 + i * 0.1, 2.08 + i * 0.1) for i in range(25)],
        WordTiming("입니다.", 5.0, 5.4),
    ]
    cleaned, trimmed = sanitize_word_repetitions(words)
    assert trimmed is True
    assert sum(1 for w in cleaned if w.text == "수냉") == 4
    assert cleaned[0].text == "서버는"
    assert cleaned[-1].text == "입니다."


def test_build_segments_from_words_and_markdown_silence_marker() -> None:
    words = [
        WordTiming("안녕하세요.", 0.2, 0.9),
        WordTiming("오늘", 1.1, 1.4),
        WordTiming("회의", 1.5, 1.8),
        WordTiming("시작합니다.", 1.9, 2.5),
        WordTiming("다음", 12.0, 12.4),
        WordTiming("안건입니다.", 12.5, 13.2),
    ]
    segs = build_segments_from_words(words)
    assert len(segs) == 3
    assert segs[0].text == "안녕하세요."
    assert segs[1].text == "오늘 회의 시작합니다."
    assert segs[2].text == "다음 안건입니다."
    assert abs(segs[2].gap_from_prev - 9.5) < 0.01

    res = TranscriptResult(
        source_path=Path("meeting.m4a"),
        duration_seconds=15.0,
        language="ko",
        detected_language="ko",
        language_probability=1.0,
        engine="crispasr",
        model="cohere-2-q8_0 (cohere-transcribe-2-q8_0.gguf)",
        compute_type="gguf",
        device="vulkan",
        vad_enabled=False,
        elapsed_seconds=0.8,
        segments=segs,
    )
    md = render_markdown(res, options=FormatOptions())
    assert "*(침묵 10초)*" in md
    assert "### [00:00:00 - 00:00:02]" in md
    assert "### [00:00:12 - 00:00:13]" in md


def test_crispasr_eta_and_setup_help() -> None:
    cpu_est = ProgressTracker(3600.0, "large-v3-turbo", engine_name="faster-whisper").initial_estimate()
    crisp_est = ProgressTracker(3600.0, "cohere-2", engine_name="crispasr").initial_estimate()
    assert crisp_est.mid_seconds < cpu_est.mid_seconds * 0.4

    runner = CliRunner()
    res = runner.invoke(cli_module.cli, ["setup-crispasr", "--help"])
    assert res.exit_code == 0
    assert "--both-quant" in res.output
    assert "--cpu-only" in res.output
    assert "SHA-256" in res.output
