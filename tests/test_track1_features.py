"""Tests for Track 1 features: health monitor, viewer timestamp seek/LLM copy, and status/updater."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk

import numpy as np

from sorimd.gui import (
    SettingsDialog,
    SorimdApp,
    TranscriptViewerDialog,
    _build_llm_meeting_prompt,
    _find_paired_audio_for_transcript,
    _parse_hms_to_seconds,
)
from sorimd.recorder import AudioPlayer, AudioRecorder, encode_float32_to_m4a
from sorimd.updater import collect_gui_status_snapshot, detect_install_context


def test_recording_health_snapshot_mute_silence_and_stall() -> None:
    rec = AudioRecorder(sample_rate=16000)
    rec._recording = True
    rec._paused = False
    rec._last_callback_mono = 100.0
    rec._silent_since_mono = 100.0
    rec._ever_heard_sound = False

    # Right after start -> ok
    assert rec.health_snapshot(now=101.0).status == "ok"

    # 6s after start with callbacks alive but silent -> startup mute warning
    rec._last_callback_mono = 105.9
    h_mute = rec.health_snapshot(now=106.0)
    assert h_mute.status == "mute_warning"
    assert "음소거" in h_mute.headline

    # Sound arrives -> ok
    rec._ever_heard_sound = True
    rec._silent_since_mono = None
    assert rec.health_snapshot(now=106.5).status == "ok"

    # Sustained silence mid-recording (>= 15s) -> silence warning
    rec._silent_since_mono = 110.0
    rec._last_callback_mono = 125.9
    h_sil = rec.health_snapshot(now=126.0)
    assert h_sil.status == "silence_warning"
    assert h_sil.silent_seconds >= 15.0

    # Callback stops arriving (>= 2.5s) -> device disconnect / stall warning
    rec._last_callback_mono = 120.0
    h_stall = rec.health_snapshot(now=123.0)
    assert h_stall.status == "stream_stalled"
    assert h_stall.stalled_seconds >= 2.5

    # Paused recording never fires warnings
    rec._paused = True
    assert rec.health_snapshot(now=200.0).status == "ok"


def test_transcript_viewer_helpers_and_clickable_timestamps_smoke(tmp_path: Path) -> None:
    assert _parse_hms_to_seconds("00:00:00") == 0.0
    assert _parse_hms_to_seconds("01:02:03") == 3723.0

    sr = 16000
    samples = (0.1 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr, dtype=np.float32) / sr)).astype(
        np.float32
    )
    m4a = encode_float32_to_m4a(samples, tmp_path / "sync.m4a", sample_rate=sr)
    md = tmp_path / "sync.transcript.md"
    md.write_text(
        "---\nmodel: cohere-2-q8_0\n---\n\n# sync\n\n### [00:00:00 - 00:00:01]\n테스트 발화입니다.\n",
        encoding="utf-8",
    )
    ctx = tmp_path / "context.md"
    ctx.write_text("| 쿠버네틱스 | Kubernetes |", encoding="utf-8")

    assert _find_paired_audio_for_transcript(md) == m4a.resolve()

    llm_prompt = _build_llm_meeting_prompt(md.read_text(encoding="utf-8"), context_path=ctx)
    assert "구조화된 한국어 회의록" in llm_prompt
    assert "쿠버네틱스" in llm_prompt
    assert "### [00:00:00 - 00:00:01]" in llm_prompt
    assert "model: cohere-2-q8_0" not in llm_prompt

    # Smoke-test SettingsDialog (2 tabs) and TranscriptViewerDialog with paired audio
    root = tk.Tk()
    root.withdraw()
    app = SorimdApp(root, initial_output_dir=tmp_path)
    root.update_idletasks()

    dlg = SettingsDialog(root, app)
    dlg.withdraw()
    dlg.update_idletasks()
    assert "sorimd v" in dlg._app_ver_var.get()
    dlg.destroy()

    viewer = TranscriptViewerDialog(
        root,
        md,
        audio_path=m4a,
        player=AudioPlayer(),
        context_file=str(ctx),
    )
    viewer.withdraw()
    viewer.update_idletasks()
    assert viewer._audio_path == m4a
    viewer._on_close()

    app._on_close()


def test_updater_detects_local_git_repo_and_status_snapshot() -> None:
    ctx = detect_install_context()
    assert ctx.mode == "git-repo"
    assert ctx.repo_root is not None
    assert (ctx.repo_root / "pyproject.toml").is_file()
    assert ctx.commit_short is not None

    snap = collect_gui_status_snapshot()
    assert snap["install"].mode == "git-repo"
    assert "cohere-2-q8_0" in snap["models_cached"]
    assert "cohere-2-q5_k" in snap["models_cached"]
    assert "cohere-2-nano" in snap["models_cached"]
    assert snap["preferred_model"] in ("cohere-2-q8_0", "cohere-2-q5_k")
