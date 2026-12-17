"""Microphone recording (streaming .wav.part -> .m4a), crash recovery, metering, and playback."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import queue
import struct
import threading
import time
from typing import Any, Callable, Literal
import wave

import av
import numpy as np
import sounddevice as sd

from sorimd.audio import decode_to_float32_16k_mono

CLIP_THRESHOLD = 0.95  # ~ -0.45 dBFS
MIN_DB = -65.0
WAV_HEADER_SIZE = 44
WAV_PART_SUFFIX = ".wav.part"
_WRITER_FLUSH_INTERVAL_SEC = 1.5
_WRITER_FSYNC_INTERVAL_SEC = 5.0

_MAPPER_PREFIXES = (
    "microsoft 사운드 매퍼",
    "microsoft sound mapper",
    "주 사운드 캡처 드라이버",
    "primary sound capture driver",
)


def linear_to_db(value: float, floor_db: float = MIN_DB) -> float:
    """Convert linear amplitude [0, 1+] to dBFS clamped at floor_db."""
    if value <= 1e-9:
        return floor_db
    return max(floor_db, min(0.0, float(20.0 * np.log10(value))))


@dataclass(frozen=True, slots=True)
class InputDeviceInfo:
    """Clean audio input device metadata for microphone selection."""

    index: int
    name: str
    hostapi_name: str
    default_samplerate: int
    max_input_channels: int
    is_default: bool = False

    def display_label(self) -> str:
        prefix = "[기본] " if self.is_default else ""
        return f"{prefix}{self.name}"


def list_input_devices(*, include_all_apis: bool = False) -> list[InputDeviceInfo]:
    """Return clean human-readable microphones, preferring Windows WASAPI over legacy duplicates."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    preferred_api_idx: int | None = None
    if not include_all_apis and platform.system() == "Windows":
        # Prefer modern Windows WASAPI, falling back to MME if WASAPI has no input devices
        for target_name in ("Windows WASAPI", "MME"):
            for api_idx, api in enumerate(hostapis):
                if api.get("name") == target_name:
                    has_inputs = any(
                        int(d.get("hostapi", -1)) == api_idx
                        and int(d.get("max_input_channels", 0)) > 0
                        and not str(d.get("name", "")).strip().lower().startswith(_MAPPER_PREFIXES)
                        for d in devices
                    )
                    if has_inputs:
                        preferred_api_idx = api_idx
                        break
            if preferred_api_idx is not None:
                break

    default_in: int | None = None
    if preferred_api_idx is not None:
        raw_def = hostapis[preferred_api_idx].get("default_input_device", -1)
        if isinstance(raw_def, int) and raw_def >= 0:
            default_in = raw_def
    else:
        try:
            default_pair = sd.default.device
            if isinstance(default_pair, (list, tuple)) and len(default_pair) >= 1:
                default_in = int(default_pair[0])
            elif isinstance(default_pair, int):
                default_in = default_pair
        except Exception:
            default_in = None

    results: list[InputDeviceInfo] = []
    seen_names: set[str] = set()
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        api_idx = int(dev.get("hostapi", 0))
        if preferred_api_idx is not None and api_idx != preferred_api_idx:
            continue

        raw_name = str(dev.get("name", f"Device {idx}")).replace("\r", " ").replace("\n", " ").strip()
        if not include_all_apis and raw_name.lower().startswith(_MAPPER_PREFIXES):
            continue
        if not include_all_apis and raw_name in seen_names:
            continue
        seen_names.add(raw_name)

        api_name = str(hostapis[api_idx].get("name", "")) if api_idx < len(hostapis) else ""
        results.append(
            InputDeviceInfo(
                index=idx,
                name=raw_name,
                hostapi_name=api_name,
                default_samplerate=int(dev.get("default_samplerate", 44100) or 44100),
                max_input_channels=max_in,
                is_default=(idx == default_in),
            )
        )

    results.sort(key=lambda d: (not d.is_default, d.index))
    if results and not any(d.is_default for d in results):
        first = results[0]
        results[0] = InputDeviceInfo(
            index=first.index,
            name=first.name,
            hostapi_name=first.hostapi_name,
            default_samplerate=first.default_samplerate,
            max_input_channels=first.max_input_channels,
            is_default=True,
        )
    return results


def _build_pcm16_wav_header(sample_rate: int, data_bytes: int, channels: int = 1) -> bytes:
    """Build a standard 44-byte RIFF/WAVE header for signed 16-bit little-endian PCM."""
    bits_per_sample = 16
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    clamped_data = max(0, min(int(data_bytes), 0xFFFFFFFF - 36))
    riff_size = 36 + clamped_data
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,  # PCM fmt chunk size
        1,  # AudioFormat = PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        clamped_data,
    )


def repair_wav_header(wav_path: Path) -> tuple[int, float]:
    """Patch RIFF/data byte counts in a PCM16 WAV file header to match actual file size.

    Useful after an abrupt crash or power loss while streaming `.wav.part`.
    Returns `(sample_rate, duration_seconds)`.
    """
    resolved = wav_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    file_size = resolved.stat().st_size
    if file_size <= WAV_HEADER_SIZE:
        raise ValueError(f"녹음 파일에 오디오 데이터가 없습니다: {resolved.name}")

    with resolved.open("r+b") as fh:
        header = fh.read(WAV_HEADER_SIZE)
        if len(header) < WAV_HEADER_SIZE or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"유효한 WAV 헤더가 아닙니다: {resolved.name}")

        channels = struct.unpack_from("<H", header, 22)[0] or 1
        sample_rate = struct.unpack_from("<I", header, 24)[0] or 44100
        bits_per_sample = struct.unpack_from("<H", header, 34)[0] or 16
        frame_bytes = max(1, channels * (bits_per_sample // 8))

        raw_data_bytes = file_size - WAV_HEADER_SIZE
        aligned_data_bytes = raw_data_bytes - (raw_data_bytes % frame_bytes)
        if aligned_data_bytes <= 0:
            raise ValueError(f"녹음 파일에 유효한 오디오 샘플이 없습니다: {resolved.name}")

        if aligned_data_bytes != raw_data_bytes:
            fh.truncate(WAV_HEADER_SIZE + aligned_data_bytes)

        patched = _build_pcm16_wav_header(sample_rate, aligned_data_bytes, channels=channels)
        fh.seek(0)
        fh.write(patched)
        fh.flush()

    duration_sec = aligned_data_bytes / float(frame_bytes * sample_rate)
    return sample_rate, duration_sec


def encode_float32_to_m4a(
    samples: np.ndarray,
    target_path: Path,
    sample_rate: int = 44100,
) -> Path:
    """Encode 1D mono float32 audio samples [-1, 1] directly to an AAC .m4a file via PyAV."""
    resolved = target_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)

    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        raise ValueError("Cannot save empty audio recording.")
    mono = np.clip(mono, -1.0, 1.0)

    tmp_path = resolved.with_name(f"{resolved.name}.tmp")
    try:
        with av.open(str(tmp_path), mode="w", format="ipod") as container:
            stream = container.add_stream("aac", rate=sample_rate)
            stream.layout = "mono"
            frame_size = 1024
            pts = 0
            total = mono.size

            for offset in range(0, total, frame_size):
                chunk = mono[offset : offset + frame_size]
                frame = av.AudioFrame.from_ndarray(
                    chunk.reshape(1, -1), format="fltp", layout="mono"
                )
                frame.sample_rate = sample_rate
                frame.pts = pts
                pts += chunk.size
                for packet in stream.encode(frame):
                    container.mux(packet)

            for packet in stream.encode(None):
                container.mux(packet)
        tmp_path.replace(resolved)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return resolved


def encode_wav_to_m4a(
    wav_path: Path,
    target_path: Path,
    *,
    on_progress: Callable[[float], None] | None = None,
    remove_source: bool = False,
) -> Path:
    """Stream-encode a PCM16 mono WAV file to standard AAC .m4a with constant low RAM.

    Writes atomically via `<target>.tmp` before replacing `<target>`, and only
    removes `wav_path` (when `remove_source=True`) after the `.m4a` is safely on disk.
    """
    src = wav_path.expanduser().resolve()
    dst = target_path.expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    sample_rate, _duration = repair_wav_header(src)
    tmp_path = dst.with_name(f"{dst.name}.tmp")
    frame_size = 1024
    read_block_frames = frame_size * 64  # ~1.5s per read block (~130KB RAM)

    try:
        with wave.open(str(src), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate() or sample_rate
            total_frames = wf.getnframes()
            if total_frames <= 0:
                raise ValueError("Cannot save empty audio recording.")
            if sampwidth != 2:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")

            with av.open(str(tmp_path), mode="w", format="ipod") as container:
                stream = container.add_stream("aac", rate=sr)
                stream.layout = "mono"
                pts = 0
                processed = 0

                while True:
                    raw = wf.readframes(read_block_frames)
                    if not raw:
                        break
                    pcm16 = np.frombuffer(raw, dtype="<i2")
                    if n_channels > 1:
                        pcm16 = pcm16.reshape(-1, n_channels).mean(axis=1).astype(np.int16)
                    mono = (pcm16.astype(np.float32) / 32768.0).reshape(-1)
                    block_len = mono.size

                    for offset in range(0, block_len, frame_size):
                        chunk = mono[offset : offset + frame_size]
                        frame = av.AudioFrame.from_ndarray(
                            chunk.reshape(1, -1), format="fltp", layout="mono"
                        )
                        frame.sample_rate = sr
                        frame.pts = pts
                        pts += chunk.size
                        for packet in stream.encode(frame):
                            container.mux(packet)

                    processed += block_len
                    if on_progress is not None and total_frames > 0:
                        on_progress(min(100.0, (processed / float(total_frames)) * 100.0))

                for packet in stream.encode(None):
                    container.mux(packet)

        tmp_path.replace(dst)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    if remove_source:
        try:
            src.unlink()
        except OSError:
            pass

    if on_progress is not None:
        on_progress(100.0)
    return dst


def find_unfinished_recordings(
    directory: Path,
    *,
    exclude: Path | None = None,
) -> list[Path]:
    """Return orphaned `*.wav.part` files left behind by an abrupt crash or power loss."""
    folder = directory.expanduser().resolve()
    if not folder.is_dir():
        return []
    excluded = exclude.expanduser().resolve() if exclude is not None else None
    found: list[Path] = []
    for cand in sorted(folder.glob(f"*{WAV_PART_SUFFIX}")):
        resolved = cand.resolve()
        if excluded is not None and resolved == excluded:
            continue
        if resolved.is_file() and resolved.stat().st_size > WAV_HEADER_SIZE:
            found.append(resolved)
    return found


def recover_unfinished_recording(part_path: Path) -> tuple[Path, float]:
    """Repair and convert an orphaned `*.wav.part` recording into a standard `.m4a` file."""
    src = part_path.expanduser().resolve()
    _, duration_sec = repair_wav_header(src)

    name = src.name
    if name.lower().endswith(WAV_PART_SUFFIX):
        stem = name[: -len(WAV_PART_SUFFIX)]
    else:
        stem = src.stem

    target = src.with_name(f"{stem}.m4a")
    counter = 1
    while target.exists():
        target = src.with_name(f"{stem}_recovered{counter}.m4a")
        counter += 1

    saved = encode_wav_to_m4a(src, target, remove_source=True)
    return saved, duration_sec


@dataclass(frozen=True, slots=True)
class AudioMeterSnapshot:
    """Real-time audio input level & clipping state."""

    rms_db: float
    peak_db: float
    clip_count: int
    is_clipping_now: bool
    zone: Literal["silent", "low", "ok", "loud", "clip"]

    def status_label(self) -> str:
        if self.is_clipping_now:
            return "찢어짐(클리핑)!"
        if self.zone == "loud":
            return "큼 (주의)"
        if self.zone == "ok":
            return "적정"
        if self.zone == "low":
            return "작음"
        return "무음"


@dataclass(frozen=True, slots=True)
class MicCheckResult:
    """Diagnostic summary for a short (e.g. 5s) microphone test recording."""

    duration_seconds: float
    rms_db: float
    speech_p90_db: float
    noise_p10_db: float
    peak_db: float
    clipped_samples: int
    clip_ratio: float
    noise_gate_suspected: bool
    status: Literal["good", "warning", "error"]
    headline: str
    advice: list[str]


def analyze_mic_samples(samples: np.ndarray, sample_rate: int) -> MicCheckResult:
    """Analyze a short microphone capture for volume, clipping, and OS noise-gating."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration = mono.size / float(max(1, sample_rate))
    if mono.size == 0:
        return MicCheckResult(
            duration_seconds=0.0,
            rms_db=MIN_DB,
            speech_p90_db=MIN_DB,
            noise_p10_db=MIN_DB,
            peak_db=MIN_DB,
            clipped_samples=0,
            clip_ratio=0.0,
            noise_gate_suspected=False,
            status="error",
            headline="오디오 입력이 감지되지 않았습니다.",
            advice=["올바른 마이크 장치가 선택되었는지와 OS 마이크 권한을 확인하세요."],
        )

    rms = float(np.sqrt(np.mean(mono * mono)))
    peak = float(np.max(np.abs(mono)))
    rms_db = round(linear_to_db(rms), 1)
    peak_db = round(linear_to_db(peak), 1)

    clipped_samples = int(np.sum(np.abs(mono) >= CLIP_THRESHOLD))
    clip_ratio = clipped_samples / float(mono.size)

    # 100ms frame RMS percentiles to inspect noise floor vs active speech
    win = max(1, int(sample_rate * 0.1))
    n_win = mono.size // win
    if n_win >= 5:
        frames = mono[: n_win * win].reshape(n_win, win)
        f_rms = np.sqrt(np.mean(frames * frames, axis=1))
        noise_p10 = float(np.percentile(f_rms, 10))
        speech_p90 = float(np.percentile(f_rms, 90))
    else:
        noise_p10 = rms
        speech_p90 = peak

    noise_p10_db = round(linear_to_db(noise_p10, floor_db=-120.0), 1)
    speech_p90_db = round(linear_to_db(speech_p90), 1)

    # Digital zero-cut noise floor (<= -90 dBFS) during speech strongly signals OS/vendor AI noise gating
    noise_gate_suspected = bool(noise_p10_db <= -90.0 and speech_p90_db > -55.0)

    advice: list[str] = []
    status: Literal["good", "warning", "error"] = "good"

    if speech_p90_db <= -58.0:
        status = "error"
        headline = "소리가 거의 들어오지 않습니다."
        advice.append("마이크가 음소거되어 있지 않은지, 다른 마이크 장치가 선택된 것은 아닌지 확인하세요.")
        advice.append("OS 입력 볼륨을 80~85%로 올린 뒤 다시 테스트하세요.")
    elif clipped_samples >= max(10, int(sample_rate * 0.002)) or peak_db >= -0.5:
        status = "warning"
        headline = "소리가 너무 커서 찢어짐(클리핑)이 발생했습니다."
        advice.append(
            f"최대 피크 {peak_db:.1f} dB / 클리핑 {clipped_samples}샘플 감지 — 마이크 입력 볼륨을 10~20% 낮추세요."
        )
    elif speech_p90_db < -46.0:
        status = "warning"
        headline = "입력 음량이 매우 작습니다 (넓은 회의실에서는 인식이 떨어질 수 있음)."
        advice.append(
            f"발화 음량 {speech_p90_db:.1f} dB (권장: -45 ~ -10 dB). 마이크 볼륨을 조금 높이거나 화자에 가까이 두세요."
        )
    else:
        headline = "마이크 음량이 STT에 적정한 범위입니다."

    if noise_gate_suspected:
        if status == "good":
            status = "warning"
            headline = "음량은 적정하지만, AI 잡음 제거/개인 모드가 켜져 있을 가능성이 높습니다."
        advice.append(
            f"무음 바닥이 {noise_p10_db:.1f} dB로 완전 차단되어 있습니다. "
            "회의실 원거리 목소리가 잘릴 수 있으니 OS 오디오 향상 / 제조사 잡음감소(개인 모드)를 끄고 '회의 모드'로 변경하세요."
        )

    if not advice:
        advice.append("아래 '방금 녹음 들어보기' 버튼으로 목소리가 또렷하게 들리는지 직접 확인해 보세요.")

    return MicCheckResult(
        duration_seconds=round(duration, 2),
        rms_db=rms_db,
        speech_p90_db=speech_p90_db,
        noise_p10_db=noise_p10_db,
        peak_db=peak_db,
        clipped_samples=clipped_samples,
        clip_ratio=round(clip_ratio, 6),
        noise_gate_suspected=noise_gate_suspected,
        status=status,
        headline=headline,
        advice=advice,
    )


class AudioRecorder:
    """Thread-safe microphone recorder supporting both in-memory (short tests) and streaming .wav.part disk mode.

    When `part_path` is provided, audio chunks are never accumulated in RAM;
    instead the non-blocking callback pushes chunks to a queue drained by a
    dedicated writer thread that flushes PCM16 WAV data to disk continuously
    for crash/power-loss resilience.
    """

    def __init__(
        self,
        device_index: int | None = None,
        sample_rate: int | None = None,
        *,
        part_path: Path | None = None,
    ) -> None:
        self.device_index = device_index
        self.part_path: Path | None = part_path.expanduser().resolve() if part_path else None
        if sample_rate is None:
            resolved_sr = 44100
            try:
                dev = (
                    sd.query_devices(device_index, kind="input")
                    if device_index is not None
                    else sd.query_devices(kind="input")
                )
                resolved_sr = int(dev.get("default_samplerate", 44100) or 44100)
            except Exception:
                resolved_sr = 44100
            self.sample_rate = resolved_sr
        else:
            self.sample_rate = sample_rate

        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._write_queue: queue.SimpleQueue[np.ndarray | None] | None = None
        self._writer_thread: threading.Thread | None = None
        self._writer_error: Exception | None = None
        self._written_samples = 0

        self._stream: sd.InputStream | None = None
        self._recording = False
        self._paused = False
        self._accumulated_sec = 0.0
        self._segment_start_mono: float | None = None

        self._level_rms = 0.0
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB
        self._clip_count = 0
        self._last_clip_mono = 0.0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def is_streaming_to_disk(self) -> bool:
        return self.part_path is not None

    @property
    def elapsed_seconds(self) -> float:
        if not self._recording:
            return 0.0
        if self._paused or self._segment_start_mono is None:
            return self._accumulated_sec
        return self._accumulated_sec + max(0.0, time.monotonic() - self._segment_start_mono)

    @property
    def level_rms(self) -> float:
        """Recent audio input RMS level normalized in [0.0, 1.0]."""
        return self._level_rms

    def reset_clip_counter(self) -> None:
        self._clip_count = 0
        self._last_clip_mono = 0.0

    def meter_snapshot(self) -> AudioMeterSnapshot:
        now = time.monotonic()
        clipping_now = (now - self._last_clip_mono) < 1.2 if self._last_clip_mono > 0 else False
        rms_db = MIN_DB if (not self._recording or self._paused) else self._rms_db
        peak_db = MIN_DB if (not self._recording or self._paused) else self._peak_db

        if clipping_now or peak_db >= -0.5:
            zone: Literal["silent", "low", "ok", "loud", "clip"] = "clip"
        elif peak_db >= -6.0:
            zone = "loud"
        elif rms_db >= -48.0 or peak_db >= -42.0:
            zone = "ok"
        elif rms_db > -58.0:
            zone = "low"
        else:
            zone = "silent"

        return AudioMeterSnapshot(
            rms_db=round(rms_db, 1),
            peak_db=round(peak_db, 1),
            clip_count=self._clip_count,
            is_clipping_now=clipping_now,
            zone=zone,
        )

    def _writer_loop(
        self,
        part_file: Path,
        q: queue.SimpleQueue[np.ndarray | None],
        sample_rate: int,
    ) -> None:
        """Background thread draining PCM chunks to disk with periodic header flush & fsync."""
        data_bytes = 0
        last_flush = time.monotonic()
        last_fsync = last_flush
        try:
            part_file.parent.mkdir(parents=True, exist_ok=True)
            with part_file.open("w+b") as fh:
                fh.write(_build_pcm16_wav_header(sample_rate, 0, channels=1))
                fh.flush()

                def _sync_header(*, do_fsync: bool) -> None:
                    cur = fh.tell()
                    fh.seek(0)
                    fh.write(_build_pcm16_wav_header(sample_rate, data_bytes, channels=1))
                    fh.seek(cur)
                    fh.flush()
                    if do_fsync:
                        try:
                            os.fsync(fh.fileno())
                        except OSError:
                            pass

                while True:
                    chunk = q.get()
                    if chunk is None:
                        break
                    if chunk.size == 0:
                        continue
                    pcm16 = np.round(np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2")
                    raw = pcm16.tobytes()
                    fh.write(raw)
                    data_bytes += len(raw)
                    self._written_samples += int(pcm16.size)

                    now = time.monotonic()
                    if now - last_flush >= _WRITER_FLUSH_INTERVAL_SEC:
                        need_fsync = (now - last_fsync) >= _WRITER_FSYNC_INTERVAL_SEC
                        _sync_header(do_fsync=need_fsync)
                        last_flush = now
                        if need_fsync:
                            last_fsync = now

                _sync_header(do_fsync=True)
        except Exception as exc:
            self._writer_error = exc

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        del frames, time_info, status
        if self._paused:
            self._level_rms = 0.0
            self._rms_db = MIN_DB
            self._peak_db = MIN_DB
            return

        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        if mono.size:
            rms = float(np.sqrt(np.mean(mono * mono)))
            peak = float(np.max(np.abs(mono)))
            self._level_rms = min(1.0, rms * 4.0)
            self._rms_db = linear_to_db(rms)
            self._peak_db = linear_to_db(peak)
            if peak >= CLIP_THRESHOLD:
                self._clip_count += 1
                self._last_clip_mono = time.monotonic()

        if self._write_queue is not None:
            self._write_queue.put(mono)
        else:
            with self._lock:
                self._chunks.append(mono)

    def start(self) -> None:
        if self._recording:
            return
        with self._lock:
            self._chunks.clear()
        self._writer_error = None
        self._written_samples = 0
        self._level_rms = 0.0
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB
        self._clip_count = 0
        self._last_clip_mono = 0.0
        self._accumulated_sec = 0.0
        self._paused = False

        if self.part_path is not None:
            q: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
            self._write_queue = q
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                args=(self.part_path, q, self.sample_rate),
                daemon=True,
                name="sorimd-wav-writer",
            )
            self._writer_thread.start()
        else:
            self._write_queue = None
            self._writer_thread = None

        try:
            self._stream = sd.InputStream(
                device=self.device_index,
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()
        except Exception:
            self._stop_writer_thread(remove_part=True)
            raise

        self._segment_start_mono = time.monotonic()
        self._recording = True

    def _stop_writer_thread(self, *, remove_part: bool = False) -> None:
        q = self._write_queue
        t = self._writer_thread
        self._write_queue = None
        self._writer_thread = None
        if q is not None:
            q.put(None)
        if t is not None:
            t.join(timeout=10.0)
        if remove_part and self.part_path is not None and self.part_path.exists():
            try:
                self.part_path.unlink()
            except OSError:
                pass

    def pause(self) -> None:
        if not self._recording or self._paused:
            return
        if self._segment_start_mono is not None:
            self._accumulated_sec += max(0.0, time.monotonic() - self._segment_start_mono)
            self._segment_start_mono = None
        self._paused = True
        self._level_rms = 0.0
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB

    def resume(self) -> None:
        if not self._recording or not self._paused:
            return
        self._segment_start_mono = time.monotonic()
        self._paused = False

    def stop_and_finalize_wav(self) -> tuple[Path, int, int]:
        """Stop streaming capture and flush the `.wav.part` file quickly (<100ms, non-blocking for UI).

        Returns `(part_path, sample_rate, written_samples)`.
        """
        if self.part_path is None:
            raise RuntimeError("stop_and_finalize_wav() requires AudioRecorder(part_path=...).")

        if self._stream is not None:
            try:
                self._stream.stop()
            finally:
                self._stream.close()
                self._stream = None
        self._recording = False
        self._paused = False
        self._level_rms = 0.0

        self._stop_writer_thread(remove_part=False)

        if self._writer_error is not None:
            raise RuntimeError(f"녹음 파일 쓰기 오류: {self._writer_error}") from self._writer_error
        if self._written_samples <= 0 or not self.part_path.is_file():
            if self.part_path.exists():
                try:
                    self.part_path.unlink()
                except OSError:
                    pass
            raise RuntimeError("녹음된 오디오 데이터가 없습니다. 마이크 연결을 확인해 주세요.")

        return self.part_path, self.sample_rate, self._written_samples

    def stop_and_get_samples(self) -> tuple[np.ndarray, int]:
        if self._stream is not None:
            try:
                self._stream.stop()
            finally:
                self._stream.close()
                self._stream = None
        self._recording = False
        self._paused = False
        self._level_rms = 0.0

        if self.part_path is not None:
            self._stop_writer_thread(remove_part=False)
            if self._writer_error is not None:
                raise RuntimeError(f"녹음 파일 쓰기 오류: {self._writer_error}") from self._writer_error
            if self._written_samples <= 0 or not self.part_path.is_file():
                raise RuntimeError("녹음된 오디오 데이터가 없습니다. 마이크 연결을 확인해 주세요.")
            with wave.open(str(self.part_path), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            pcm16 = np.frombuffer(raw, dtype="<i2")
            return pcm16.astype(np.float32) / 32768.0, self.sample_rate

        with self._lock:
            if not self._chunks:
                raise RuntimeError("녹음된 오디오 데이터가 없습니다. 마이크 연결을 확인해 주세요.")
            merged = np.concatenate(self._chunks, axis=0)
            self._chunks.clear()

        return merged, self.sample_rate

    def stop_and_save_m4a(
        self,
        target_path: Path,
        *,
        on_progress: Callable[[float], None] | None = None,
    ) -> Path:
        if self.part_path is not None:
            wav_part, _, _ = self.stop_and_finalize_wav()
            return encode_wav_to_m4a(
                wav_part,
                target_path,
                on_progress=on_progress,
                remove_source=True,
            )
        merged, sr = self.stop_and_get_samples()
        return encode_float32_to_m4a(merged, target_path, sample_rate=sr)

    def abort(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            finally:
                self._stream.close()
                self._stream = None
        self._recording = False
        self._paused = False
        self._level_rms = 0.0
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB
        self._stop_writer_thread(remove_part=True)
        with self._lock:
            self._chunks.clear()


class AudioPlayer:
    """Simple non-blocking audio player for mic test samples and saved .m4a/.wav/.mp3 files."""

    def __init__(self) -> None:
        self._playing = False
        self._lock = threading.Lock()

    @property
    def is_playing(self) -> bool:
        return self._playing

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            try:
                sd.stop()
            except Exception:
                pass

    def play_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        on_finished: Any = None,
    ) -> None:
        self.stop()
        mono = np.asarray(samples, dtype=np.float32).reshape(-1)

        def _run() -> None:
            with self._lock:
                self._playing = True
            try:
                sd.play(mono, samplerate=sample_rate)
                sd.wait()
            except Exception:
                pass
            finally:
                with self._lock:
                    self._playing = False
                if on_finished is not None:
                    on_finished()

        threading.Thread(target=_run, daemon=True).start()

    def play_file(
        self,
        audio_path: Path,
        on_finished: Any = None,
        on_error: Any = None,
    ) -> None:
        self.stop()

        def _run() -> None:
            with self._lock:
                self._playing = True
            try:
                samples = decode_to_float32_16k_mono(audio_path)
                if not self._playing:
                    return
                sd.play(samples, samplerate=16000)
                sd.wait()
            except Exception as exc:
                if on_error is not None:
                    on_error(str(exc))
            finally:
                with self._lock:
                    self._playing = False
                if on_finished is not None:
                    on_finished()

        threading.Thread(target=_run, daemon=True).start()
