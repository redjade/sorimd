"""Audio probing, discovery, and PyAV-based decoding (no system ffmpeg required)."""

from __future__ import annotations

from pathlib import Path
import gc
import io
import wave

import av
import numpy as np

from sorimd.models import SUPPORTED_AUDIO_EXTENSIONS, AudioInfo


def discover_audio_files(inputs: list[Path], recursive: bool = False) -> list[Path]:
    """Expand files and directories into a deterministic sorted list of audio paths."""
    found: list[Path] = []
    seen: set[Path] = set()

    for raw_path in inputs:
        path = raw_path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {raw_path}")

        if path.is_file():
            if path not in seen:
                found.append(path)
                seen.add(path)
        elif path.is_dir():
            iterator = path.rglob("*") if recursive else path.glob("*")
            candidates = sorted(
                p
                for p in iterator
                if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
            )
            for candidate in candidates:
                resolved = candidate.resolve()
                if resolved not in seen:
                    found.append(resolved)
                    seen.add(resolved)
        else:
            raise ValueError(f"Unsupported input path: {raw_path}")

    return found


def probe_audio(path: Path) -> AudioInfo:
    """Inspect an audio file (including .m4a/AAC) using bundled PyAV libraries."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    size_bytes = resolved.stat().st_size

    with av.open(str(resolved)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in: {resolved}")

        stream = audio_streams[0]
        duration_sec = 0.0
        if container.duration is not None:
            duration_sec = float(container.duration) / float(av.time_base)
        elif stream.duration is not None and stream.time_base is not None:
            duration_sec = float(stream.duration * stream.time_base)
        else:
            # Fallback: scan packet durations if container header omitted duration
            total_samples = 0
            sample_rate = stream.rate or 16000
            for frame in container.decode(audio=0):
                total_samples += frame.samples
            duration_sec = total_samples / float(sample_rate)

        codec_name = stream.codec_context.name if stream.codec_context else "unknown"
        sample_rate = int(stream.rate or 0)
        channels = int(stream.channels or 0)
        bit_rate = stream.bit_rate or container.bit_rate

    return AudioInfo(
        path=resolved,
        size_bytes=size_bytes,
        duration_seconds=max(0.0, duration_sec),
        codec=codec_name,
        sample_rate=sample_rate,
        channels=channels,
        bit_rate=int(bit_rate) if bit_rate else None,
    )


def decode_to_float32_16k_mono(source_path: Path) -> np.ndarray:
    """Decode any PyAV-readable audio (.m4a, .mp3, etc.) to 16kHz mono float32 ndarray.

    Compatible with PyAV 19+ (avoids faster-whisper's deprecated `metadata_errors` kwarg)
    and frees resampler buffers explicitly for 16GB RAM multi-file safety.
    """
    resolved = source_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {source_path}")

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    raw_buffer = io.BytesIO()

    with av.open(str(resolved), mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in: {resolved}")

        frame_iter = container.decode(audio=0)
        while True:
            try:
                frame = next(frame_iter)
            except StopIteration:
                break
            except av.error.InvalidDataError:
                continue

            for resampled in resampler.resample(frame):
                arr = np.asarray(resampled.to_ndarray(), dtype=np.int16)
                raw_buffer.write(arr.tobytes())

        for flushed in resampler.resample(None):
            arr = np.asarray(flushed.to_ndarray(), dtype=np.int16)
            raw_buffer.write(arr.tobytes())

    del resampler
    gc.collect()

    pcm16 = np.frombuffer(raw_buffer.getbuffer(), dtype=np.int16)
    return pcm16.astype(np.float32) / 32768.0


def decode_to_wav_16k_mono(source_path: Path, target_wav_path: Path) -> Path:
    """Decode any PyAV-readable audio (.m4a, .mp3, etc.) to 16kHz mono PCM16 WAV.

    Useful for whisper.cpp or external engines without requiring system ffmpeg.
    """
    resolved = source_path.expanduser().resolve()
    target_wav_path.parent.mkdir(parents=True, exist_ok=True)

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks: list[bytes] = []

    with av.open(str(resolved)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in: {resolved}")

        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(np.asarray(arr, dtype=np.int16).tobytes())

        for flushed in resampler.resample(None):
            arr = flushed.to_ndarray()
            chunks.append(np.asarray(arr, dtype=np.int16).tobytes())

    with wave.open(str(target_wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"".join(chunks))

    return target_wav_path


def estimate_cpu_time_minutes(
    duration_seconds: float,
    model_name: str = "cohere-2",
    engine_name: str = "crispasr",
) -> tuple[float, float]:
    """Return a rough (low_min, high_min) runtime estimate for CrispASR, Vulkan Whisper, or CPU int8."""
    if engine_name == "crispasr":
        # Calibrated on AMD Ryzen 7 PRO 7840U (Radeon 780M Vulkan iGPU + CPU fallback):
        # - cohere-2 Q8_0: ~17.7x Vulkan (0.056 RTF) / ~7.0x CPU (0.143 RTF)
        # - cohere-2 Q5_K: ~19.8x Vulkan (0.050 RTF) / ~8.1x CPU (0.123 RTF)
        # - cohere-2-nano: ~35x Vulkan (0.028 RTF) / ~24x CPU (0.042 RTF)
        crisp_ranges: dict[str, tuple[float, float]] = {
            "cohere-2": (0.045, 0.13),
            "cohere-2-q8_0": (0.050, 0.14),
            "cohere-2-q5_k": (0.045, 0.12),
            "cohere-2-nano": (0.025, 0.06),
        }
        low_rtf, high_rtf = crisp_ranges.get(model_name, (0.045, 0.14))
        return (
            round((duration_seconds * low_rtf) / 60.0, 1),
            round((duration_seconds * high_rtf) / 60.0, 1),
        )

    if engine_name == "whisper-cpp":
        # Vulkan AMD/Intel iGPU rough RTF ranges (3-4x faster than CPU int8)
        vk_ranges: dict[str, tuple[float, float]] = {
            "large-v3-turbo": (0.06, 0.16),
            "large-v3-turbo-q8_0": (0.06, 0.16),
            "large-v3-turbo-q5_0": (0.05, 0.14),
            "large-v3-turbo-fp16": (0.08, 0.20),
            "large-v3": (0.18, 0.40),
            "medium": (0.08, 0.20),
            "small": (0.04, 0.10),
            "tiny": (0.02, 0.05),
        }
        low_rtf, high_rtf = vk_ranges.get(model_name, (0.06, 0.18))
        return (
            round((duration_seconds * low_rtf) / 60.0, 1),
            round((duration_seconds * high_rtf) / 60.0, 1),
        )

    # Real-time factor (elapsed / audio_duration) ranges on modern Intel/AMD laptops
    # (Calibrated: large-v3-turbo CPU int8 measured ~0.28x on Ryzen 7 7840U)
    rtf_ranges: dict[str, tuple[float, float]] = {
        "large-v3-turbo": (0.24, 0.48),
        "turbo": (0.24, 0.48),
        "large-v3": (0.65, 1.30),
        "medium": (0.28, 0.60),
        "small": (0.11, 0.25),
        "tiny": (0.04, 0.10),
    }
    low_rtf, high_rtf = rtf_ranges.get(model_name, (0.25, 0.55))
    return (
        round((duration_seconds * low_rtf) / 60.0, 1),
        round((duration_seconds * high_rtf) / 60.0, 1),
    )
