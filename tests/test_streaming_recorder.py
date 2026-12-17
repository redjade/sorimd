"""Tests for streaming .wav.part disk recording, crash recovery, chunked .m4a encode, and power guard."""

from __future__ import annotations

from pathlib import Path
import queue
import threading

import numpy as np

from sorimd.audio import probe_audio
from sorimd.power import ThreadSleepGuard, prevent_system_sleep
from sorimd.recorder import (
    AudioRecorder,
    _build_pcm16_wav_header,
    _LoopbackRingBuffer,
    encode_wav_to_m4a,
    find_unfinished_recordings,
    is_loopback_supported,
    list_loopback_devices,
    recover_unfinished_recording,
    repair_wav_header,
    resample_mono_linear,
    soft_mix_audio,
)


def test_streaming_wav_recording_does_not_accumulate_ram_and_encodes_m4a(tmp_path: Path) -> None:
    sr = 16000
    part_path = tmp_path / "2026-12-17_190000_recording.wav.part"
    rec = AudioRecorder(sample_rate=sr, part_path=part_path)

    # Start writer thread directly without opening a physical mic device
    q: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
    rec._write_queue = q
    rec._writer_thread = threading.Thread(
        target=rec._writer_loop,
        args=(part_path, q, sr),
        daemon=True,
    )
    rec._writer_thread.start()
    rec._recording = True

    # Feed 2.0 seconds of 440Hz sine wave in 0.1s chunks (plus a paused chunk that must be dropped)
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    full = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    step = sr // 10
    for offset in range(0, full.size, step):
        frame = full[offset : offset + step].reshape(-1, 1)
        rec._callback(frame, step, None, None)

    rec._paused = True
    rec._callback(np.ones((step, 1), dtype=np.float32), step, None, None)
    rec._paused = False

    # Confirm zero RAM chunk accumulation
    assert rec._chunks == []

    wav_out, out_sr, n_samples = rec.stop_and_finalize_wav()
    assert wav_out == part_path.resolve()
    assert out_sr == sr
    assert n_samples == sr * 2
    assert part_path.is_file()

    # Stream-encode to .m4a and verify progress + atomic cleanup
    progress_values: list[float] = []
    m4a_path = tmp_path / "2026-12-17_190000_recording.m4a"
    saved = encode_wav_to_m4a(
        wav_out,
        m4a_path,
        on_progress=progress_values.append,
        remove_source=True,
    )
    assert saved == m4a_path.resolve()
    assert saved.is_file()
    assert not part_path.exists()
    assert progress_values and progress_values[-1] == 100.0

    info = probe_audio(saved)
    assert info.codec == "aac"
    assert 1.8 <= info.duration_seconds <= 2.3


def test_crash_recovery_repairs_unflushed_header_and_trailing_odd_byte(tmp_path: Path) -> None:
    sr = 16000
    part = tmp_path / "2026-12-17_191500_recording.wav.part"
    active_part = tmp_path / "active.wav.part"

    # Simulate an abrupt power loss: header still says data_bytes=0, plus 1.5s PCM16 + 1 stray odd byte
    t = np.arange(int(sr * 1.5), dtype=np.float32) / float(sr)
    pcm16 = np.round(0.15 * np.sin(2.0 * np.pi * 300.0 * t) * 32767.0).astype("<i2")
    part.write_bytes(_build_pcm16_wav_header(sr, 0, channels=1) + pcm16.tobytes() + b"\x7f")
    active_part.write_bytes(_build_pcm16_wav_header(sr, 0, channels=1) + pcm16.tobytes())

    found = find_unfinished_recordings(tmp_path, exclude=active_part)
    assert found == [part.resolve()]

    repaired_sr, dur = repair_wav_header(part)
    assert repaired_sr == sr
    assert abs(dur - 1.5) < 0.02

    # Pre-create target .m4a to verify non-clobbering recovery filename
    existing = tmp_path / "2026-12-17_191500_recording.m4a"
    existing.write_bytes(b"existing")

    recovered_path, rec_dur = recover_unfinished_recording(part)
    assert recovered_path.name == "2026-12-17_191500_recording_recovered1.m4a"
    assert recovered_path.is_file()
    assert not part.exists()
    assert existing.read_bytes() == b"existing"
    assert abs(rec_dur - 1.5) < 0.02

    info = probe_audio(recovered_path)
    assert info.codec == "aac"
    assert 1.3 <= info.duration_seconds <= 1.8


def test_power_sleep_guard_and_context_manager() -> None:
    guard = ThreadSleepGuard()
    assert guard.is_active is False
    guard.acquire()
    guard.acquire()
    assert guard.is_active is True
    guard.release()
    assert guard.is_active is True
    guard.release()
    assert guard.is_active is False
    # Extra release is a safe no-op
    guard.release()
    assert guard.is_active is False

    with prevent_system_sleep(enabled=True) as active:
        assert isinstance(active, bool)
    with prevent_system_sleep(enabled=False) as active_off:
        assert active_off is False


def test_resample_soft_mix_and_loopback_ring_buffer() -> None:
    # 1) Resample 48kHz -> 44.1kHz
    src = np.linspace(-0.5, 0.5, num=4800, dtype=np.float32)
    dst = resample_mono_linear(src, 48000, 44100)
    assert dst.size == 4410
    assert abs(float(dst[0]) - (-0.5)) < 1e-3

    # 2) Unity gain when only one side speaks; soft-limited when both exceed 0.90
    mic_solo = np.array([0.3, -0.4, 0.8], dtype=np.float32)
    zero = np.zeros_like(mic_solo)
    assert np.allclose(soft_mix_audio(mic_solo, zero), mic_solo, atol=1e-6)

    loud_both = soft_mix_audio(
        np.array([0.85, -0.85], dtype=np.float32),
        np.array([0.85, -0.85], dtype=np.float32),
    )
    assert np.all(np.abs(loud_both) <= 1.0)
    assert loud_both[0] > 0.95 and loud_both[1] < -0.95

    # 3) Ring buffer zero-pads silence and caps overflow
    buf = _LoopbackRingBuffer(max_samples=1024)
    assert np.all(buf.pop(100) == 0.0)
    buf.push(np.ones(800, dtype=np.float32) * 0.25)
    buf.push(np.ones(800, dtype=np.float32) * 0.5)
    # Overflow dropped oldest 576 samples -> remaining 224 of 0.25 + 800 of 0.5
    popped = buf.pop(1024)
    assert abs(float(popped[0]) - 0.25) < 1e-5
    assert abs(float(popped[-1]) - 0.5) < 1e-5
    assert np.all(buf.pop(50) == 0.0)


def test_streaming_recorder_mixes_mic_and_stereo_loopback(tmp_path: Path) -> None:
    mic_sr = 44100
    lb_sr = 48000
    part_path = tmp_path / "meeting_mix.wav.part"
    rec = AudioRecorder(sample_rate=mic_sr, part_path=part_path, capture_loopback=True)
    rec._loopback_sr = lb_sr
    rec._loopback_channels = 2

    q: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
    rec._write_queue = q
    rec._writer_thread = threading.Thread(
        target=rec._writer_loop,
        args=(part_path, q, mic_sr),
        daemon=True,
    )
    rec._writer_thread.start()
    rec._recording = True

    # Push 0.5s of stereo 48kHz loopback (0.4 on L/R) + 0.5s of mono 44.1kHz mic (0.2)
    lb_stereo = np.full((lb_sr // 2, 2), 0.4, dtype=np.float32)
    rec._loopback_callback(lb_stereo.tobytes(), lb_sr // 2, None, None)

    mic_mono = np.full((mic_sr // 2, 1), 0.2, dtype=np.float32)
    rec._callback(mic_mono, mic_sr // 2, None, None)

    wav_out, out_sr, n_samples = rec.stop_and_finalize_wav()
    assert out_sr == mic_sr
    assert n_samples == mic_sr // 2

    # Read mixed PCM back: should be ~0.6 (0.2 mic + 0.4 loopback)
    import wave

    with wave.open(str(wav_out), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    assert 0.55 <= float(np.median(pcm)) <= 0.65

    if is_loopback_supported():
        devs = list_loopback_devices()
        assert isinstance(devs, list)
