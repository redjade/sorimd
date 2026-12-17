"""Microphone recording (streaming .wav.part -> .m4a), crash recovery, metering, and playback."""

from __future__ import annotations

from collections import deque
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

try:
    import pyaudiowpatch as _pyaudio  # type: ignore[import-not-found]
except Exception:
    _pyaudio = None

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


@dataclass(frozen=True, slots=True)
class LoopbackDeviceInfo:
    """Windows WASAPI Loopback playback device metadata for video-meeting capture."""

    index: int
    name: str
    default_samplerate: int
    channels: int
    is_default: bool = False

    def display_label(self) -> str:
        clean = self.name.removesuffix(" [Loopback]").strip()
        prefix = "[기본] " if self.is_default else ""
        return f"{prefix}{clean}"


def is_loopback_supported() -> bool:
    """Return True when Windows WASAPI Loopback capture (PyAudioWPatch) is available."""
    return platform.system() == "Windows" and _pyaudio is not None


def list_loopback_devices() -> list[LoopbackDeviceInfo]:
    """Return Windows WASAPI Loopback output devices (default playback device first)."""
    if not is_loopback_supported():
        return []

    pa = _pyaudio.PyAudio()
    try:
        wasapi = pa.get_host_api_info_by_type(_pyaudio.paWASAPI)
        def_out_idx = int(wasapi.get("defaultOutputDevice", -1))
        def_out_name = ""
        if def_out_idx >= 0:
            try:
                def_out_name = str(pa.get_device_info_by_index(def_out_idx).get("name", "")).strip()
            except Exception:
                def_out_name = ""

        results: list[LoopbackDeviceInfo] = []
        seen: set[str] = set()
        for dev in pa.get_loopback_device_info_generator():
            raw_name = str(dev.get("name", "")).replace("\r", " ").replace("\n", " ").strip()
            if not raw_name or raw_name in seen:
                continue
            seen.add(raw_name)
            is_def = bool(def_out_name and def_out_name in raw_name)
            sr = int(dev.get("defaultSampleRate", 48000) or 48000)
            ch = max(1, int(dev.get("maxInputChannels", 2) or 2))
            results.append(
                LoopbackDeviceInfo(
                    index=int(dev["index"]),
                    name=raw_name,
                    default_samplerate=sr,
                    channels=ch,
                    is_default=is_def,
                )
            )
    finally:
        pa.terminate()

    results.sort(key=lambda d: (not d.is_default, d.index))
    if results and not any(d.is_default for d in results):
        first = results[0]
        results[0] = LoopbackDeviceInfo(
            index=first.index,
            name=first.name,
            default_samplerate=first.default_samplerate,
            channels=first.channels,
            is_default=True,
        )
    return results


def resample_mono_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Fast linear resampler for matching WASAPI loopback rate to the microphone rate."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return mono
    dst_len = max(1, int(round(mono.size * (float(dst_rate) / float(src_rate)))))
    if dst_len == mono.size:
        return mono
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def soft_mix_audio(mic: np.ndarray, loopback: np.ndarray) -> np.ndarray:
    """Mix microphone + loopback at full unity gain with gentle soft-limiting above 0.90.

    Keeps solo speech at full natural loudness (no -6dB attenuation) while preventing
    harsh digital clipping if both local and remote speakers talk loudly simultaneously.
    """
    summed = np.asarray(mic, dtype=np.float32) + np.asarray(loopback, dtype=np.float32)
    threshold = 0.90
    headroom = 0.10
    abs_val = np.abs(summed)
    over = abs_val > threshold
    if np.any(over):
        limited = threshold + headroom * np.tanh((abs_val[over] - threshold) / headroom)
        summed = summed.copy()
        summed[over] = np.copysign(limited, summed[over])
    return np.clip(summed, -1.0, 1.0).astype(np.float32)


class _LoopbackRingBuffer:
    """Thread-safe bounded FIFO buffer for non-blocking loopback-to-mic mixing."""

    def __init__(self, max_samples: int) -> None:
        self._max_samples = max(1024, int(max_samples))
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._total = 0

    def push(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        with self._lock:
            self._chunks.append(arr)
            self._total += int(arr.size)
            # Drop oldest backlog if loopback ever drifts ahead of mic master clock
            while self._total > self._max_samples and self._chunks:
                overflow = self._total - self._max_samples
                head = self._chunks[0]
                if head.size <= overflow:
                    self._chunks.popleft()
                    self._total -= int(head.size)
                else:
                    self._chunks[0] = head[overflow:]
                    self._total -= overflow

    def pop(self, n_samples: int) -> np.ndarray:
        """Pop up to n_samples; zero-pads missing tail when PC speaker is silent."""
        if n_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        out = np.zeros(n_samples, dtype=np.float32)
        filled = 0
        with self._lock:
            while filled < n_samples and self._chunks:
                head = self._chunks[0]
                need = n_samples - filled
                if head.size <= need:
                    out[filled : filled + head.size] = head
                    filled += int(head.size)
                    self._total -= int(head.size)
                    self._chunks.popleft()
                else:
                    out[filled:] = head[:need]
                    self._chunks[0] = head[need:]
                    self._total -= need
                    filled = n_samples
        return out

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._total = 0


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
class RecordingHealthSnapshot:
    """Real-time recording health diagnostics (startup mute, sustained silence, device disconnect)."""

    status: Literal["ok", "mute_warning", "silence_warning", "stream_stalled"]
    headline: str
    silent_seconds: float = 0.0
    stalled_seconds: float = 0.0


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
        capture_loopback: bool = False,
        loopback_device_index: int | None = None,
    ) -> None:
        self.device_index = device_index
        self.part_path: Path | None = part_path.expanduser().resolve() if part_path else None
        self.capture_loopback = bool(capture_loopback)
        self.loopback_device_index = loopback_device_index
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

        # Optional Windows WASAPI Loopback state (video meeting system audio)
        self._loopback_buf = _LoopbackRingBuffer(max_samples=int(self.sample_rate * 0.6))
        self._loopback_pa: Any = None
        self._loopback_stream: Any = None
        self._loopback_sr: int = self.sample_rate
        self._loopback_channels: int = 2
        self._loopback_rms_db: float = MIN_DB
        self._loopback_last_mono: float = 0.0
        self.loopback_device_name: str = ""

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
        self._last_callback_mono = 0.0
        self._silent_since_mono: float | None = None
        self._ever_heard_sound = False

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

    @property
    def loopback_rms_db(self) -> float:
        """Recent PC system output (loopback) RMS level in dBFS (MIN_DB when silent/inactive)."""
        if not self.capture_loopback or not self._recording or self._paused:
            return MIN_DB
        if time.monotonic() - self._loopback_last_mono > 0.35:
            return MIN_DB
        return round(self._loopback_rms_db, 1)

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

    def health_snapshot(
        self,
        *,
        now: float | None = None,
        startup_mute_sec: float = 5.0,
        ongoing_silence_sec: float = 15.0,
        stall_sec: float = 2.5,
    ) -> RecordingHealthSnapshot:
        """Detect muted mic at start, sustained silence, or audio device disconnect mid-recording."""
        if not self._recording or self._paused:
            return RecordingHealthSnapshot(status="ok", headline="")

        cur = time.monotonic() if now is None else float(now)
        stalled = max(0.0, cur - self._last_callback_mono) if self._last_callback_mono > 0 else 0.0
        if stalled >= stall_sec:
            return RecordingHealthSnapshot(
                status="stream_stalled",
                headline=f"⚠ 마이크 입력 중단 ({stalled:.0f}초) — 장치 연결/블루투스 상태를 확인하세요!",
                stalled_seconds=round(stalled, 1),
            )

        silent_sec = (
            max(0.0, cur - self._silent_since_mono)
            if self._silent_since_mono is not None
            else 0.0
        )
        if not self._ever_heard_sound and silent_sec >= startup_mute_sec:
            return RecordingHealthSnapshot(
                status="mute_warning",
                headline=f"⚠ 시작 후 {silent_sec:.0f}초째 소리 없음 — 마이크 음소거(Mute)가 켜져 있나요?",
                silent_seconds=round(silent_sec, 1),
            )
        if self._ever_heard_sound and silent_sec >= ongoing_silence_sec:
            return RecordingHealthSnapshot(
                status="silence_warning",
                headline=f"⚠ {silent_sec:.0f}초째 완전 무음 — 마이크 음소거/연결 상태를 확인하세요",
                silent_seconds=round(silent_sec, 1),
            )

        return RecordingHealthSnapshot(
            status="ok",
            headline="",
            silent_seconds=round(silent_sec, 1),
            stalled_seconds=round(stalled, 1),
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

    def _loopback_callback(
        self,
        in_data: bytes,
        frame_count: int,
        time_info: Any,
        status: Any,
    ) -> tuple[None, int]:
        del frame_count, time_info, status
        cont = int(_pyaudio.paContinue) if _pyaudio is not None else 0
        if self._paused or not in_data:
            return (None, cont)

        arr = np.frombuffer(in_data, dtype=np.float32)
        if arr.size == 0:
            return (None, cont)

        if self._loopback_channels > 1:
            usable = (arr.size // self._loopback_channels) * self._loopback_channels
            mono = arr[:usable].reshape(-1, self._loopback_channels).mean(axis=1).astype(np.float32)
        else:
            mono = arr.copy()

        if mono.size:
            rms = float(np.sqrt(np.mean(mono * mono)))
            self._loopback_rms_db = linear_to_db(rms)
            self._loopback_last_mono = time.monotonic()
            if self._loopback_sr != self.sample_rate:
                mono = resample_mono_linear(mono, self._loopback_sr, self.sample_rate)
            self._loopback_buf.push(mono)

        return (None, cont)

    def _start_loopback_stream(self) -> None:
        if not is_loopback_supported():
            raise RuntimeError(
                "화상회의(PC 출력) 동시 녹음은 Windows WASAPI Loopback(PyAudioWPatch) 환경에서만 지원됩니다."
            )
        devices = list_loopback_devices()
        if not devices:
            raise RuntimeError("캡처할 Windows 오디오 출력(스피커/헤드셋) 장치를 찾을 수 없습니다.")

        chosen: LoopbackDeviceInfo | None = None
        if self.loopback_device_index is not None:
            for d in devices:
                if d.index == self.loopback_device_index:
                    chosen = d
                    break
        if chosen is None:
            chosen = devices[0]

        self._loopback_sr = chosen.default_samplerate
        self._loopback_channels = chosen.channels
        self.loopback_device_name = chosen.display_label()
        self._loopback_buf.clear()
        self._loopback_rms_db = MIN_DB
        self._loopback_last_mono = 0.0

        pa = _pyaudio.PyAudio()
        try:
            stream = pa.open(
                format=_pyaudio.paFloat32,
                channels=chosen.channels,
                rate=chosen.default_samplerate,
                input=True,
                input_device_index=chosen.index,
                frames_per_buffer=1024,
                stream_callback=self._loopback_callback,
            )
            stream.start_stream()
            self._loopback_pa = pa
            self._loopback_stream = stream
        except Exception:
            pa.terminate()
            raise

    def _stop_loopback_stream(self) -> None:
        stream = self._loopback_stream
        pa = self._loopback_pa
        self._loopback_stream = None
        self._loopback_pa = None
        if stream is not None:
            try:
                stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass
        self._loopback_buf.clear()
        self._loopback_rms_db = MIN_DB
        self._loopback_last_mono = 0.0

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

        now_mono = time.monotonic()
        self._last_callback_mono = now_mono

        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        if mono.size:
            rms = float(np.sqrt(np.mean(mono * mono)))
            peak = float(np.max(np.abs(mono)))
            self._level_rms = min(1.0, rms * 4.0)
            self._rms_db = linear_to_db(rms)
            self._peak_db = linear_to_db(peak)
            if peak >= CLIP_THRESHOLD:
                self._clip_count += 1
                self._last_clip_mono = now_mono

            has_sound = (self._rms_db > -55.0) or (self._peak_db > -48.0)
            if has_sound:
                self._ever_heard_sound = True
                self._silent_since_mono = None
            elif self._silent_since_mono is None:
                self._silent_since_mono = now_mono

        if self.capture_loopback and mono.size:
            lb_chunk = self._loopback_buf.pop(int(mono.size))
            out_chunk = soft_mix_audio(mono, lb_chunk)
        else:
            out_chunk = mono

        if self._write_queue is not None:
            self._write_queue.put(out_chunk)
        else:
            with self._lock:
                self._chunks.append(out_chunk)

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
        self._last_callback_mono = 0.0
        self._silent_since_mono: float | None = None
        self._ever_heard_sound = False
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
            if self.capture_loopback:
                self._start_loopback_stream()
            self._stream = sd.InputStream(
                device=self.device_index,
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()
        except Exception:
            self._stop_loopback_stream()
            self._stop_writer_thread(remove_part=True)
            raise

        self._segment_start_mono = time.monotonic()
        self._last_callback_mono = self._segment_start_mono
        self._silent_since_mono = self._segment_start_mono
        self._ever_heard_sound = False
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
        self._loopback_buf.clear()
        self._level_rms = 0.0
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB

    def resume(self) -> None:
        if not self._recording or not self._paused:
            return
        self._loopback_buf.clear()
        now_mono = time.monotonic()
        self._segment_start_mono = now_mono
        self._last_callback_mono = now_mono
        self._silent_since_mono = now_mono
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
        self._stop_loopback_stream()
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
        self._stop_loopback_stream()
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
        self._stop_loopback_stream()
        self._recording = False
        self._paused = False
        self._level_rms = 0.0
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB
        self._stop_writer_thread(remove_part=True)
        with self._lock:
            self._chunks.clear()


class AudioPlayer:
    """Simple non-blocking audio player with cached timestamp-seek playback."""

    def __init__(self) -> None:
        self._playing = False
        self._play_token = 0
        self._lock = threading.Lock()
        self._cache_key: tuple[Path, int] | None = None
        self._cache_samples: np.ndarray | None = None

    @property
    def is_playing(self) -> bool:
        return self._playing

    def stop(self) -> None:
        with self._lock:
            self._play_token += 1
            self._playing = False
            try:
                sd.stop()
            except Exception:
                pass

    def _load_cached_16k(self, audio_path: Path) -> np.ndarray:
        resolved = audio_path.expanduser().resolve()
        mtime_ns = resolved.stat().st_mtime_ns
        key = (resolved, mtime_ns)
        with self._lock:
            if self._cache_key == key and self._cache_samples is not None:
                return self._cache_samples
        samples = decode_to_float32_16k_mono(resolved)
        with self._lock:
            self._cache_key = key
            self._cache_samples = samples
        return samples

    def play_samples(
        self,
        samples: np.ndarray,
        sample_rate: int,
        on_finished: Any = None,
    ) -> None:
        self.stop()
        mono = np.asarray(samples, dtype=np.float32).reshape(-1)

        with self._lock:
            token = self._play_token
            self._playing = True

        def _run() -> None:
            try:
                sd.play(mono, samplerate=sample_rate)
                sd.wait()
            except Exception:
                pass
            finally:
                should_notify = False
                with self._lock:
                    if self._play_token == token:
                        self._playing = False
                        should_notify = True
                if should_notify and on_finished is not None:
                    on_finished()

        threading.Thread(target=_run, daemon=True).start()

    def play_file(
        self,
        audio_path: Path,
        on_finished: Any = None,
        on_error: Any = None,
    ) -> None:
        self.play_file_from(audio_path, 0.0, on_finished=on_finished, on_error=on_error)

    def play_file_from(
        self,
        audio_path: Path,
        start_seconds: float,
        on_finished: Any = None,
        on_error: Any = None,
    ) -> None:
        """Play an audio file starting from `start_seconds` (cached 16kHz decode for instant seek)."""
        self.stop()
        with self._lock:
            token = self._play_token
            self._playing = True

        def _run() -> None:
            try:
                samples = self._load_cached_16k(audio_path)
                with self._lock:
                    if self._play_token != token:
                        return
                start_idx = max(0, int(round(max(0.0, float(start_seconds)) * 16000.0)))
                if start_idx >= samples.size:
                    start_idx = max(0, samples.size - 16000)
                sd.play(samples[start_idx:], samplerate=16000)
                sd.wait()
            except Exception as exc:
                if on_error is not None:
                    on_error(str(exc))
            finally:
                should_notify = False
                with self._lock:
                    if self._play_token == token:
                        self._playing = False
                        should_notify = True
                if should_notify and on_finished is not None:
                    on_finished()

        threading.Thread(target=_run, daemon=True).start()
