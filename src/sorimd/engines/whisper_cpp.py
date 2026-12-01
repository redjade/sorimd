"""Pluggable whisper.cpp (Vulkan AMD/Intel GPU & CPU) backend adapter.

Supports:
- Auto-discovery of managed Vulkan `whisper-cli.exe` (`sorimd setup-vulkan`)
- Model aliases (`large-v3-turbo`, `large-v3-turbo-q5_0`, etc.) and local `.bin` paths
- Automatic Silero VAD GGML model (`--vad -vm ...`) + `-mc 0` hallucination guard
- Live streaming progress updates (`on_progress`) for CLI & GUI ETA displays
- PyAV `.m4a` -> temporary 16kHz mono WAV decoding (zero external ffmpeg required)
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

from sorimd.audio import decode_to_wav_16k_mono, probe_audio
from sorimd.doctor import default_cpu_threads
from sorimd.engines.base import (
    EngineUnavailableError,
    OfflineModelMissingError,
    ProgressCallback,
    TranscribeConfig,
)
from sorimd.models import (
    Segment,
    TranscriptResult,
    find_cached_ggml_model,
    find_cached_ggml_vad_model,
    pull_ggml_model,
)
from sorimd.vulkan import find_whisper_cpp_binary, is_vulkan_binary

_PROGRESS_RE = re.compile(r"progress\s*=\s*(\d+)\s*%")
_TS_END_RE = re.compile(r"-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})\]")
_VULKAN_DEV_RE = re.compile(r"ggml_vulkan:\s*\d+\s*=\s*([^(\r\n]+)")


def _build_combined_prompt(initial_prompt: str | None, hotwords: str | None) -> str | None:
    parts: list[str] = []
    if initial_prompt and initial_prompt.strip():
        parts.append(initial_prompt.strip())
    if hotwords and hotwords.strip():
        parts.append(f"주요 용어: {hotwords.strip()}")
    merged = " ".join(parts).strip()
    return merged or None


class WhisperCppEngine:
    """Adapter invoking `whisper-cli.exe` with Vulkan (AMD/Intel/NVIDIA) GPU acceleration."""

    name = "whisper-cpp"

    def __init__(self, config: TranscribeConfig) -> None:
        self.config = config

    def _resolve_binary(self) -> Path:
        found = find_whisper_cpp_binary(self.config.whisper_cpp_bin)
        if found is None:
            raise EngineUnavailableError(
                "whisper-cli.exe was not found. Install the portable AMD/Intel Vulkan build once with: "
                "'sorimd setup-vulkan' (or pass '--whisper-cpp-bin <path>')."
            )
        return found

    def _resolve_model(self) -> Path:
        cached = find_cached_ggml_model(self.config.model, cache_dir=self.config.cache_dir)
        if cached is not None:
            return cached

        if self.config.offline:
            raise OfflineModelMissingError(
                f"GGML model '{self.config.model}' is not cached locally (offline mode is default). "
                f"Run 'sorimd setup-vulkan', 'sorimd models pull {self.config.model} --engine whisper-cpp', "
                "or pass '--online' to allow automatic download."
            )

        downloaded, _ = pull_ggml_model(
            self.config.model,
            cache_dir=self.config.cache_dir,
            include_vad=self.config.vad_filter,
        )
        return downloaded

    def _resolve_vad_model(self) -> Path | None:
        if not self.config.vad_filter:
            return None
        if self.config.whisper_cpp_vad_model is not None:
            cand = self.config.whisper_cpp_vad_model.expanduser().resolve()
            return cand if cand.is_file() else None
        return find_cached_ggml_vad_model(cache_dir=self.config.cache_dir)

    def transcribe(
        self,
        audio_path: Path,
        on_progress: ProgressCallback | None = None,
    ) -> TranscriptResult:
        binary = self._resolve_binary()
        model_path = self._resolve_model()
        vad_path = self._resolve_vad_model()
        resolved = audio_path.expanduser().resolve()
        info = probe_audio(resolved)

        threads = self.config.cpu_threads or default_cpu_threads()
        started = time.perf_counter()
        use_vulkan = is_vulkan_binary(binary) and not self.config.whisper_cpp_no_gpu
        detected_gpu: str | None = None
        stderr_lines: list[str] = []

        with tempfile.TemporaryDirectory(prefix="sorimd-wcpp-") as tmp_dir:
            tmp = Path(tmp_dir)
            wav_path = tmp / "input_16k.wav"
            out_prefix = tmp / "output"
            decode_to_wav_16k_mono(resolved, wav_path)

            cmd: list[str] = [
                str(binary),
                "-m",
                str(model_path),
                "-f",
                str(wav_path),
                "-l",
                self.config.language or "auto",
                "-t",
                str(threads),
                "-bs",
                str(self.config.beam_size),
                "-pp",
                "-oj",
                "-of",
                str(out_prefix),
            ]
            if not self.config.condition_on_previous_text:
                cmd.extend(["-mc", "0"])
            if self.config.whisper_cpp_no_gpu:
                cmd.append("-ng")

            combined_prompt = _build_combined_prompt(
                self.config.initial_prompt, self.config.hotwords
            )
            if combined_prompt:
                cmd.extend(["--prompt", combined_prompt])

            if vad_path is not None:
                cmd.extend(["--vad", "-vm", str(vad_path)])

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(binary.parent),
            )

            seen_segments = 0
            lock = threading.Lock()

            def _report(pos_sec: float) -> None:
                if on_progress is not None and info.duration_seconds > 0:
                    on_progress(min(pos_sec, info.duration_seconds), info.duration_seconds, seen_segments)

            def _read_stdout() -> None:
                nonlocal seen_segments
                assert proc.stdout is not None
                for line in proc.stdout:
                    m = _TS_END_RE.search(line)
                    if m:
                        hh, mm, ss, ms = (int(x) for x in m.groups())
                        pos = hh * 3600 + mm * 60 + ss + (ms / 1000.0)
                        with lock:
                            seen_segments += 1
                            _report(pos)

            def _read_stderr() -> None:
                nonlocal detected_gpu
                assert proc.stderr is not None
                for line in proc.stderr:
                    stderr_lines.append(line)
                    if detected_gpu is None:
                        gm = _VULKAN_DEV_RE.search(line)
                        if gm:
                            detected_gpu = gm.group(1).strip()
                    pm = _PROGRESS_RE.search(line)
                    if pm and info.duration_seconds > 0:
                        pct = int(pm.group(1))
                        with lock:
                            _report(info.duration_seconds * (pct / 100.0))

            t_out = threading.Thread(target=_read_stdout, daemon=True)
            t_err = threading.Thread(target=_read_stderr, daemon=True)
            t_out.start()
            t_err.start()
            returncode = proc.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)

            if returncode != 0:
                tail = "".join(stderr_lines).strip()[-1000:]
                raise RuntimeError(f"whisper-cli failed with exit code {returncode}: {tail}")

            json_file = Path(f"{out_prefix}.json")
            if not json_file.is_file():
                raise RuntimeError("whisper-cli succeeded but did not produce JSON output.")

            payload = json.loads(json_file.read_text(encoding="utf-8"))

        raw_items = payload.get("transcription", [])
        segments: list[Segment] = []
        prev_end = 0.0

        for idx, item in enumerate(raw_items, start=1):
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            offsets = item.get("offsets", {})
            start = float(offsets.get("from", 0)) / 1000.0
            end = float(offsets.get("to", 0)) / 1000.0
            gap = round(max(0.0, start - prev_end), 3) if segments else 0.0
            prev_end = max(prev_end, end)
            segments.append(
                Segment(
                    id=idx,
                    start=round(start, 3),
                    end=round(end, 3),
                    text=text,
                    gap_from_prev=gap,
                )
            )

        elapsed = time.perf_counter() - started
        result_lang = payload.get("result", {}).get("language") or (
            self.config.language or "auto"
        )
        if not use_vulkan:
            device_label = "cpu"
        elif detected_gpu:
            device_label = f"vulkan ({detected_gpu})"
        else:
            device_label = "vulkan"

        warnings: list[str] = []
        if self.config.vad_filter and vad_path is None:
            warnings.append(
                "Silero VAD GGML model not found; ran without VAD. "
                "Run 'sorimd models pull large-v3-turbo --engine whisper-cpp' to download it."
            )
        if not segments and info.duration_seconds > 0:
            warnings.append(
                "No speech segments were detected. Try '--no-vad' or verify the recording volume."
            )

        return TranscriptResult(
            source_path=resolved,
            duration_seconds=info.duration_seconds,
            language=self.config.language or "auto",
            detected_language=str(result_lang),
            language_probability=1.0,
            engine=self.name,
            model=model_path.name,
            compute_type="ggml",
            device=device_label,
            vad_enabled=vad_path is not None,
            elapsed_seconds=elapsed,
            segments=segments,
            warnings=warnings,
        )
