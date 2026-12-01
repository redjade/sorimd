"""Tests for real .m4a (AAC) probing and decoding via PyAV."""

from __future__ import annotations

from pathlib import Path
import wave

import av
import numpy as np

from sorimd.audio import (
    decode_to_float32_16k_mono,
    decode_to_wav_16k_mono,
    discover_audio_files,
    probe_audio,
)


def create_synthetic_m4a(target_path: Path, duration_sec: float = 1.5, sample_rate: int = 44100) -> Path:
    """Create a real AAC-encoded .m4a file using PyAV (no external ffmpeg required)."""
    with av.open(str(target_path), mode="w", format="ipod") as container:
        stream = container.add_stream("aac", rate=sample_rate)
        stream.layout = "mono"
        frame_size = 1024
        total_samples = int(duration_sec * sample_rate)
        pts = 0
        t_offset = 0

        while t_offset < total_samples:
            n = min(frame_size, total_samples - t_offset)
            t = (np.arange(n, dtype=np.float32) + t_offset) / float(sample_rate)
            # Soft 440Hz tone so it's valid non-empty audio
            samples = (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="fltp", layout="mono")
            frame.sample_rate = sample_rate
            frame.pts = pts
            pts += n
            t_offset += n
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode(None):
            container.mux(packet)

    return target_path


def test_probe_and_decode_real_m4a(tmp_path: Path) -> None:
    m4a_file = create_synthetic_m4a(tmp_path / "sample_meeting.m4a", duration_sec=2.0)
    info = probe_audio(m4a_file)

    assert info.codec == "aac"
    assert info.sample_rate == 44100
    assert info.channels == 1
    assert 1.8 <= info.duration_seconds <= 2.3
    assert info.size_bytes > 0

    wav_file = decode_to_wav_16k_mono(m4a_file, tmp_path / "decoded.wav")
    assert wav_file.is_file()
    with wave.open(str(wav_file), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        wav_duration = wf.getnframes() / float(wf.getframerate())
        assert 1.8 <= wav_duration <= 2.3

    arr = decode_to_float32_16k_mono(m4a_file)
    assert arr.dtype == np.float32
    assert arr.ndim == 1
    assert 1.8 <= (len(arr) / 16000.0) <= 2.3
    assert np.max(np.abs(arr)) <= 1.0


def test_discover_audio_files_from_directory(tmp_path: Path) -> None:
    create_synthetic_m4a(tmp_path / "b_lecture.m4a", duration_sec=0.5)
    create_synthetic_m4a(tmp_path / "a_meeting.m4a", duration_sec=0.5)
    (tmp_path / "ignore.txt").write_text("not audio", encoding="utf-8")

    found = discover_audio_files([tmp_path])
    assert [p.name for p in found] == ["a_meeting.m4a", "b_lecture.m4a"]
