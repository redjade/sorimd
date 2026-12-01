"""Tests for ETA estimation, live progress snapshots, resource monitoring, and .m4a recording."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from sorimd.audio import probe_audio
from sorimd.recorder import encode_float32_to_m4a, list_input_devices
from sorimd.telemetry import (
    ProgressTracker,
    ResourceMonitor,
    format_duration_short,
)


def test_format_duration_short() -> None:
    assert format_duration_short(42) == "42s"
    assert format_duration_short(125) == "2m 05s"
    assert format_duration_short(3749) == "1h 02m 29s"


def test_progress_tracker_initial_and_live_eta() -> None:
    base_wall = datetime(2026, 11, 25, 15, 0, 0, tzinfo=timezone.utc)
    clock = {"wall": base_wall, "mono": 100.0}

    tracker = ProgressTracker(
        duration_seconds=3600.0,  # 1 hour audio
        model_name="large-v3-turbo",
        monitor=ResourceMonitor(),
        now_fn=lambda: clock["wall"],
        monotonic_fn=lambda: clock["mono"],
    )

    init_est = tracker.initial_estimate()
    assert init_est.low_seconds > 0
    assert init_est.low_seconds < init_est.mid_seconds < init_est.high_seconds
    assert init_est.eta_mid > base_wall
    summary = init_est.format_summary()
    assert "ETA" in summary and "range" in summary

    # Advance 180s wall/mono after transcribing 600s of audio (0.30x RTF -> 3000s * 0.30 = 900s left)
    clock["wall"] = base_wall + timedelta(seconds=180)
    clock["mono"] = 280.0
    snap = tracker.update(pos_seconds=600.0, segment_count=120)

    assert abs(snap.percent - (600.0 / 3600.0 * 100.0)) < 0.2
    assert abs(snap.elapsed_seconds - 180.0) < 0.1
    assert 850.0 <= snap.remaining_seconds <= 950.0
    assert snap.eta > clock["wall"]
    line = snap.format_line()
    assert "rem ~" in line
    assert "ETA " in line
    assert "CPU " in line
    assert "App RAM " in line


def test_encode_float32_to_m4a_and_list_devices(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(int(sr * 1.2), dtype=np.float32) / float(sr)
    samples = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    out_m4a = encode_float32_to_m4a(samples, tmp_path / "rec.m4a", sample_rate=sr)
    assert out_m4a.is_file()
    info = probe_audio(out_m4a)
    assert info.codec == "aac"
    assert 1.0 <= info.duration_seconds <= 1.5

    devices = list_input_devices()
    assert isinstance(devices, list)
