"""Tests for mic diagnostics, clean WASAPI device filtering, paired rename, prefs, and GUI."""

from __future__ import annotations

from pathlib import Path
import platform
import tkinter as tk

import numpy as np
import pytest

from sorimd.gui import MicCheckDialog, SettingsDialog, SorimdApp, TranscriptViewerDialog, _strip_frontmatter
from sorimd.gui_prefs import (
    GuiPreferences,
    list_recordings_in_dir,
    load_gui_prefs,
    rename_recording_and_transcripts,
    save_gui_prefs,
)
from sorimd.recorder import (
    AudioPlayer,
    analyze_mic_samples,
    encode_float32_to_m4a,
    list_input_devices,
)


def test_analyze_mic_samples_good_clipped_quiet_and_noisegate() -> None:
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / float(sr)

    # 1) Good level (~ -18 dBFS speech + natural -45 dBFS room noise)
    rng = np.random.default_rng(42)
    good = (0.14 * np.sin(2 * np.pi * 300 * t) + 0.005 * rng.standard_normal(t.size)).astype(np.float32)
    res_good = analyze_mic_samples(good, sr)
    assert res_good.status == "good"
    assert res_good.noise_gate_suspected is False
    assert res_good.clipped_samples == 0

    # 1b) Raw laptop mic without OS boost at 80-85% (~ -42 dBFS speech) should pass as good
    raw_ok = (0.011 * np.sin(2 * np.pi * 300 * t) + 0.0005 * rng.standard_normal(t.size)).astype(np.float32)
    res_raw_ok = analyze_mic_samples(raw_ok, sr)
    assert res_raw_ok.status == "good"

    # 1c) Truly quiet (~ -50 dBFS speech) should warn
    quiet = (0.004 * np.sin(2 * np.pi * 300 * t) + 0.0002 * rng.standard_normal(t.size)).astype(np.float32)
    res_quiet = analyze_mic_samples(quiet, sr)
    assert res_quiet.status == "warning"

    # 2) Clipped audio (amplitude 1.0 -> clipping detected)
    clipped = np.clip(1.5 * np.sin(2 * np.pi * 300 * t), -1.0, 1.0).astype(np.float32)
    res_clip = analyze_mic_samples(clipped, sr)
    assert res_clip.status == "warning"
    assert res_clip.clipped_samples > 100

    # 3) Hard AI noise-gate signature (0.0 digital silence for 30% + speech for 70%)
    gated = np.zeros(sr * 3, dtype=np.float32)
    gated[sr:] = (0.12 * np.sin(2 * np.pi * 300 * t[sr:])).astype(np.float32)
    res_gate = analyze_mic_samples(gated, sr)
    assert res_gate.noise_gate_suspected is True
    assert res_gate.status == "warning"

    # 4) Near-silent mic
    silent = (0.0002 * rng.standard_normal(t.size)).astype(np.float32)
    res_silent = analyze_mic_samples(silent, sr)
    assert res_silent.status == "error"


def test_list_input_devices_hides_windows_sound_mapper() -> None:
    devices = list_input_devices()
    assert isinstance(devices, list)
    if platform.system() == "Windows" and devices:
        for dev in devices:
            assert "사운드 매퍼" not in dev.name
            assert "Sound Mapper" not in dev.name


def test_rename_recording_and_transcripts_moves_all_siblings(tmp_path: Path) -> None:
    sr = 16000
    samples = (0.1 * np.sin(2 * np.pi * 440 * np.arange(sr, dtype=np.float32) / sr)).astype(np.float32)
    m4a = encode_float32_to_m4a(samples, tmp_path / "2026-12-01_raw.m4a", sample_rate=sr)
    md = tmp_path / "2026-12-01_raw.transcript.md"
    js = tmp_path / "2026-12-01_raw.transcript.json"
    md.write_text("# test", encoding="utf-8")
    js.write_text("{}", encoding="utf-8")

    moved = rename_recording_and_transcripts(m4a, "weekly-sync.m4a")
    assert moved["changed"] is True
    assert moved["audio_path"].name == "weekly-sync.m4a"
    assert moved["audio_path"].is_file()
    assert not m4a.exists()
    assert (tmp_path / "weekly-sync.transcript.md").is_file()
    assert (tmp_path / "weekly-sync.transcript.json").is_file()

    rows = list_recordings_in_dir(tmp_path)
    assert len(rows) == 1
    assert rows[0]["name"] == "weekly-sync.m4a"
    assert rows[0]["has_transcript"] is True

    with pytest.raises(ValueError):
        rename_recording_and_transcripts(moved["audio_path"], "bad/name")


def test_gui_prefs_roundtrip(tmp_path: Path) -> None:
    prefs_file = tmp_path / "prefs.json"
    orig = GuiPreferences(
        engine="whisper-cpp",
        model="large-v3-turbo",
        language="ko",
        offline=True,
        auto_stt=False,
        output_dir=str(tmp_path / "recs"),
        glossary_file=str(tmp_path / "glossary.txt"),
        prompt="주간 회의",
        device_name="[기본] 마이크",
    )
    save_gui_prefs(orig, prefs_file)
    loaded = load_gui_prefs(prefs_file)
    assert loaded.engine == "whisper-cpp"
    assert loaded.auto_stt is False
    assert loaded.prompt == "주간 회의"
    assert loaded.device_name == "[기본] 마이크"


def test_gui_main_and_dialogs_smoke(tmp_path: Path) -> None:
    root = tk.Tk()
    root.withdraw()
    app = SorimdApp(root, initial_output_dir=tmp_path)
    root.update_idletasks()

    mic_dlg = MicCheckDialog(
        root, device_index=None, device_label="Test Mic", player=AudioPlayer()
    )
    mic_dlg.withdraw()
    mic_dlg.update_idletasks()
    mic_dlg._on_close()

    cfg_dlg = SettingsDialog(root, app)
    cfg_dlg.withdraw()
    cfg_dlg.update_idletasks()
    cfg_dlg.destroy()

    md = tmp_path / "sample.transcript.md"
    md.write_text("---\nmodel: large-v3-turbo\n---\n\n# sample\n\n테스트 내용\n", encoding="utf-8")
    assert _strip_frontmatter(md.read_text(encoding="utf-8")).startswith("# sample")
    viewer = TranscriptViewerDialog(root, md)
    viewer.withdraw()
    viewer.update_idletasks()
    viewer.destroy()

    app._on_close()
