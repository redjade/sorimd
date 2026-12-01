"""Microphone recording (.m4a), dBFS/clipping metering, mic diagnostics, and playback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
import threading
import time
from typing import Any, Literal

import av
import numpy as np
import sounddevice as sd

from sorimd.audio import decode_to_float32_16k_mono

CLIP_THRESHOLD = 0.95  # ~ -0.45 dBFS
MIN_DB = -65.0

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

    with av.open(str(resolved), mode="w", format="ipod") as container:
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

    return resolved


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
        advice.append(f"최대 피크 {peak_db:.1f} dB / 클리핑 {clipped_samples}샘플 감지 — 마이크 입력 볼륨을 10~20% 낮추세요.")
    elif speech_p90_db < -46.0:
        status = "warning"
        headline = "입력 음량이 매우 작습니다 (넓은 회의실에서는 인식이 떨어질 수 있음)."
        advice.append(f"발화 음량 {speech_p90_db:.1f} dB (권장: -45 ~ -10 dB). 마이크 볼륨을 조금 높이거나 화자에 가까이 두세요.")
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
    """Thread-safe microphone recorder with pause/resume, dBFS/clipping meter, and .m4a export."""

    def __init__(
        self,
        device_index: int | None = None,
        sample_rate: int | None = None,
    ) -> None:
        self.device_index = device_index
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
        with self._lock:
            self._chunks.append(mono)

    def start(self) -> None:
        if self._recording:
            return
        with self._lock:
            self._chunks.clear()
        self._level_rms = 0.0
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB
        self._clip_count = 0
        self._last_clip_mono = 0.0
        self._accumulated_sec = 0.0
        self._paused = False

        self._stream = sd.InputStream(
            device=self.device_index,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        self._segment_start_mono = time.monotonic()
        self._recording = True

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

        with self._lock:
            if not self._chunks:
                raise RuntimeError("녹음된 오디오 데이터가 없습니다. 마이크 연결을 확인해 주세요.")
            merged = np.concatenate(self._chunks, axis=0)
            self._chunks.clear()

        return merged, self.sample_rate

    def stop_and_save_m4a(self, target_path: Path) -> Path:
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
