"""Pluggable CrispASR (Cohere Transcribe 2.0 GGUF + Vulkan/CPU) local STT engine.

Uses the bundled `crispasr.dll` C-ABI directly via `ctypes`:
- Loads the model ONCE per session (zero reload overhead across chunks or multi-file batches)
- Checks live system RAM right before execution when `model='cohere-2'` to pick
  `cohere-2-q8_0` (high quality) vs `cohere-2-q5_k` (16GB low-memory) automatically
- Splits 16kHz float32 PCM at quiet points every ~35s (matching Cohere's reference chunking),
  emitting real-time progress + ETA updates (`on_progress`) after every chunk
- Reconstructs pause- and punctuation-aware `Segment` objects from 10ms word timestamps,
  preserving sorimd's `[HH:MM:SS - HH:MM:SS]` & `*(침묵 N초)*` Markdown/JSON contract
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from sorimd.audio import decode_to_float32_16k_mono
from sorimd.crispasr_runtime import find_crispasr_library, is_crispasr_vulkan
from sorimd.doctor import default_cpu_threads
from sorimd.engines.base import (
    EngineUnavailableError,
    OfflineModelMissingError,
    ProgressCallback,
    TranscribeConfig,
)
from sorimd.models import (
    CRISPASR_MODEL_SPECS,
    CrispASRModelSelection,
    Segment,
    TranscriptResult,
    pull_crispasr_model,
    resolve_crispasr_model_for_run,
)
from sorimd.vulkan import detect_vulkan_devices

SAMPLE_RATE = 16000
DEFAULT_MAX_CHUNK_SEC = 35.0
DEFAULT_SEARCH_TAIL_SEC = 5.0
DEFAULT_QUIET_WINDOW_MS = 100
DEFAULT_SEGMENT_GAP_SEC = 0.9
DEFAULT_MAX_SEGMENT_SEC = 12.0
DEFAULT_MAX_SEGMENT_WORDS = 35
_SENTENCE_END_CHARS = (".", "?", "!", "。", "？", "！")


@dataclass(frozen=True, slots=True)
class WordTiming:
    """Single word with absolute start/end timestamps in seconds."""

    text: str
    start: float
    end: float


def split_pcm_quiet_chunks(
    pcm: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    search_tail_sec: float = DEFAULT_SEARCH_TAIL_SEC,
    window_ms: int = DEFAULT_QUIET_WINDOW_MS,
) -> list[tuple[int, int]]:
    """Split mono float32 PCM into <= max_chunk_sec slices at quietest 100ms tail points.

    Mirrors Cohere Transcribe 2's reference long-form chunking (quietest 100ms
    inside the last 5s of each 35s window) so quality matches single-pass C++
    chunking while giving sorimd live per-chunk progress & ETA updates.
    """
    total = int(pcm.size)
    if total <= 0:
        return []

    max_samples = max(1, int(round(max_chunk_sec * sample_rate)))
    tail_samples = max(1, int(round(search_tail_sec * sample_rate)))
    win_samples = max(1, int(round((window_ms / 1000.0) * sample_rate)))

    chunks: list[tuple[int, int]] = []
    pos = 0
    while pos < total:
        remaining = total - pos
        if remaining <= max_samples:
            chunks.append((pos, total))
            break

        win_end = pos + max_samples
        search_start = max(pos + win_samples, win_end - tail_samples)
        tail = pcm[search_start:win_end]

        n_frames = tail.size // win_samples
        if n_frames <= 0:
            cut = win_end
        else:
            trimmed = tail[: n_frames * win_samples].reshape(n_frames, win_samples)
            # Mean squared energy per 100ms window
            energies = np.mean(trimmed * trimmed, axis=1)
            best_idx = int(np.argmin(energies))
            cut = search_start + best_idx * win_samples + (win_samples // 2)
            if cut <= pos:
                cut = win_end

        chunks.append((pos, cut))
        pos = cut

    return chunks


def sanitize_word_repetitions(
    words: list[WordTiming],
    *,
    max_consecutive_same: int = 4,
    max_consecutive_bigram: int = 3,
) -> tuple[list[WordTiming], bool]:
    """Suppress runaway repetition loops (e.g. from aggressive hotwords boosting).

    Returns `(cleaned_words, loop_trimmed)`.
    """
    if not words:
        return [], False

    cleaned: list[WordTiming] = []
    trimmed = False
    same_run = 0
    prev_norm = ""

    for w in words:
        norm = w.text.strip().lower()
        if not norm:
            continue
        if norm == prev_norm:
            same_run += 1
        else:
            same_run = 1
            prev_norm = norm

        if same_run > max_consecutive_same:
            trimmed = True
            continue
        cleaned.append(w)

    # Also guard 2-word alternating loops ("A B A B A B ...")
    if len(cleaned) >= 2 * (max_consecutive_bigram + 1):
        out: list[WordTiming] = []
        bigram_run = 0
        last_pair: tuple[str, str] | None = None
        idx = 0
        while idx < len(cleaned):
            if idx + 1 < len(cleaned):
                pair = (cleaned[idx].text.strip().lower(), cleaned[idx + 1].text.strip().lower())
                if pair == last_pair:
                    bigram_run += 1
                    if bigram_run > max_consecutive_bigram:
                        trimmed = True
                        idx += 2
                        continue
                else:
                    last_pair = pair
                    bigram_run = 1
            out.append(cleaned[idx])
            idx += 1
        cleaned = out

    return cleaned, trimmed


def build_segments_from_words(
    words: list[WordTiming],
    *,
    segment_gap_sec: float = DEFAULT_SEGMENT_GAP_SEC,
    max_segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
    max_segment_words: int = DEFAULT_MAX_SEGMENT_WORDS,
) -> list[Segment]:
    """Group word-level timestamps into natural pause- and sentence-bounded Segments."""
    if not words:
        return []

    segments: list[Segment] = []
    buf: list[WordTiming] = []
    prev_seg_end = 0.0

    def _flush() -> None:
        nonlocal prev_seg_end
        if not buf:
            return
        text = " ".join(w.text.strip() for w in buf if w.text.strip()).strip()
        if not text:
            buf.clear()
            return
        start = max(0.0, buf[0].start)
        end = max(start, buf[-1].end)
        gap = round(max(0.0, start - prev_seg_end), 3) if segments else 0.0
        prev_seg_end = max(prev_seg_end, end)
        segments.append(
            Segment(
                id=len(segments) + 1,
                start=round(start, 3),
                end=round(end, 3),
                text=text,
                gap_from_prev=gap,
            )
        )
        buf.clear()

    for w in words:
        text = w.text.strip()
        if not text:
            continue

        if buf:
            prev = buf[-1]
            pause = max(0.0, w.start - prev.end)
            span = max(0.0, w.end - buf[0].start)
            prev_ended_sentence = prev.text.strip().endswith(_SENTENCE_END_CHARS)

            if (
                pause >= segment_gap_sec
                or prev_ended_sentence
                or span >= max_segment_sec
                or len(buf) >= max_segment_words
            ):
                _flush()

        buf.append(w)

    _flush()
    return segments


class _CrispASRNative:
    """Thin ctypes wrapper around `crispasr.dll` / `libcrispasr.so` C-ABI."""

    def __init__(self, lib_path: Path) -> None:
        self.lib_path = lib_path.resolve()
        self._dll_dir_handle: Any = None
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(str(self.lib_path.parent))

        lib = ctypes.CDLL(str(self.lib_path))
        self._lib = lib

        # Bind core session C-ABI signatures
        lib.crispasr_set_gpu_backend.argtypes = [ctypes.c_char_p]
        lib.crispasr_set_gpu_backend.restype = None

        lib.crispasr_session_open_explicit.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.crispasr_session_open_explicit.restype = ctypes.c_void_p

        lib.crispasr_session_close.argtypes = [ctypes.c_void_p]
        lib.crispasr_session_close.restype = None

        lib.crispasr_session_transcribe_lang.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_char_p,
        ]
        lib.crispasr_session_transcribe_lang.restype = ctypes.c_void_p

        lib.crispasr_session_result_n_segments.argtypes = [ctypes.c_void_p]
        lib.crispasr_session_result_n_segments.restype = ctypes.c_int

        lib.crispasr_session_result_segment_text.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.crispasr_session_result_segment_text.restype = ctypes.c_char_p

        lib.crispasr_session_result_n_words.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.crispasr_session_result_n_words.restype = ctypes.c_int

        lib.crispasr_session_result_word_text.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.crispasr_session_result_word_text.restype = ctypes.c_char_p

        lib.crispasr_session_result_word_t0.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.crispasr_session_result_word_t0.restype = ctypes.c_int64

        lib.crispasr_session_result_word_t1.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.crispasr_session_result_word_t1.restype = ctypes.c_int64

        lib.crispasr_session_result_free.argtypes = [ctypes.c_void_p]
        lib.crispasr_session_result_free.restype = None

        # Optional setters (available in v0.8.58+)
        self._has_transcript_mode = hasattr(lib, "crispasr_session_set_transcript_mode")
        if self._has_transcript_mode:
            lib.crispasr_session_set_transcript_mode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.crispasr_session_set_transcript_mode.restype = ctypes.c_int

        self._has_word_timestamps = hasattr(lib, "crispasr_session_set_word_timestamps")
        if self._has_word_timestamps:
            lib.crispasr_session_set_word_timestamps.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.crispasr_session_set_word_timestamps.restype = ctypes.c_int

        self._has_hotwords = hasattr(lib, "crispasr_session_set_hotwords")
        if self._has_hotwords:
            lib.crispasr_session_set_hotwords.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_float,
            ]
            lib.crispasr_session_set_hotwords.restype = ctypes.c_int

    def open_session(
        self,
        model_path: Path,
        *,
        backend: str,
        threads: int,
        use_vulkan: bool,
    ) -> int:
        self._lib.crispasr_set_gpu_backend(b"vulkan" if use_vulkan else b"cpu")
        handle = self._lib.crispasr_session_open_explicit(
            str(model_path).encode("utf-8"),
            backend.encode("utf-8"),
            int(threads),
        )
        if not handle:
            raise RuntimeError(
                f"CrispASR failed to open model '{model_path.name}' (backend={backend}, "
                f"device={'vulkan' if use_vulkan else 'cpu'})."
            )
        if self._has_word_timestamps:
            self._lib.crispasr_session_set_word_timestamps(handle, 1)
        return int(handle)

    def configure_session(
        self,
        handle: int,
        *,
        transcript_mode: str,
        hotwords: str | None,
        hotwords_boost: float,
    ) -> None:
        if self._has_transcript_mode:
            mode_val = "clean" if transcript_mode.strip().lower() == "clean" else "verbatim"
            self._lib.crispasr_session_set_transcript_mode(handle, mode_val.encode("utf-8"))
        if self._has_hotwords:
            if hotwords and hotwords.strip() and hotwords_boost > 0:
                self._lib.crispasr_session_set_hotwords(
                    handle,
                    hotwords.strip().encode("utf-8"),
                    ctypes.c_float(float(hotwords_boost)),
                )
            else:
                self._lib.crispasr_session_set_hotwords(handle, b"", ctypes.c_float(0.0))

    def transcribe_chunk(
        self,
        handle: int,
        chunk_pcm: np.ndarray,
        *,
        language: str | None,
        offset_sec: float,
    ) -> tuple[list[WordTiming], str]:
        contig = np.ascontiguousarray(chunk_pcm, dtype=np.float32)
        lang_bytes = (language or "auto").encode("utf-8")
        res = self._lib.crispasr_session_transcribe_lang(
            handle,
            contig.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(contig.size),
            lang_bytes,
        )
        if not res:
            return [], ""

        words: list[WordTiming] = []
        fallback_texts: list[str] = []
        try:
            n_seg = int(self._lib.crispasr_session_result_n_segments(res))
            for i_seg in range(n_seg):
                raw_seg = self._lib.crispasr_session_result_segment_text(res, i_seg)
                if raw_seg:
                    fallback_texts.append(raw_seg.decode("utf-8", errors="replace").strip())

                n_words = int(self._lib.crispasr_session_result_n_words(res, i_seg))
                for i_w in range(n_words):
                    raw_w = self._lib.crispasr_session_result_word_text(res, i_seg, i_w)
                    if not raw_w:
                        continue
                    w_txt = raw_w.decode("utf-8", errors="replace").strip()
                    if not w_txt:
                        continue
                    t0_cs = int(self._lib.crispasr_session_result_word_t0(res, i_seg, i_w))
                    t1_cs = int(self._lib.crispasr_session_result_word_t1(res, i_seg, i_w))
                    start = offset_sec + max(0.0, t0_cs / 100.0)
                    end = offset_sec + max(max(0.0, t0_cs / 100.0), t1_cs / 100.0)
                    words.append(WordTiming(text=w_txt, start=start, end=end))
        finally:
            self._lib.crispasr_session_result_free(res)

        return words, " ".join(t for t in fallback_texts if t).strip()

    def close_session(self, handle: int) -> None:
        if handle:
            self._lib.crispasr_session_close(handle)


class CrispASREngine:
    """Local offline CrispASR engine for Cohere Transcribe 2.0 (Vulkan iGPU & CPU)."""

    name = "crispasr"

    def __init__(self, config: TranscribeConfig) -> None:
        self.config = config
        self._native: _CrispASRNative | None = None
        self._session_handle: int | None = None
        self._session_key: tuple[Path, bool, int] | None = None
        self.last_selection: CrispASRModelSelection | None = None

    def close(self) -> None:
        if self._native is not None and self._session_handle is not None:
            try:
                self._native.close_session(self._session_handle)
            except Exception:
                pass
        self._session_handle = None
        self._session_key = None

    def __del__(self) -> None:
        self.close()

    def _resolve_library(self) -> Path:
        found = find_crispasr_library(self.config.crispasr_lib)
        if found is None:
            raise EngineUnavailableError(
                "crispasr.dll was not found. Install the portable Cohere Transcribe 2 runtime once with: "
                "'sorimd setup-crispasr' (or pass '--crispasr-lib <path>')."
            )
        return found

    def _resolve_model_for_run(self) -> tuple[CrispASRModelSelection, Path]:
        selection = resolve_crispasr_model_for_run(
            self.config.model,
            cache_dir=self.config.cache_dir,
            offline=self.config.offline,
        )
        self.last_selection = selection

        if selection.model_path is not None:
            return selection, selection.model_path

        if self.config.offline:
            raise OfflineModelMissingError(
                f"CrispASR model '{selection.selected_model}' is not cached locally (offline mode is default). "
                f"Run 'sorimd setup-crispasr', 'sorimd models pull {selection.selected_model}', "
                "or pass '--online' to allow automatic download."
            )

        resolved_alias, downloaded = pull_crispasr_model(
            selection.selected_model,
            cache_dir=self.config.cache_dir,
        )
        updated = CrispASRModelSelection(
            requested_model=selection.requested_model,
            selected_model=resolved_alias,
            preferred_model=selection.preferred_model,
            model_path=downloaded,
            auto_switched=selection.auto_switched,
            reason=selection.reason,
            warning=selection.warning,
            total_ram_gb=selection.total_ram_gb,
            available_ram_gb=selection.available_ram_gb,
        )
        self.last_selection = updated
        return updated, downloaded

    def _ensure_session(
        self,
        lib_path: Path,
        model_path: Path,
        *,
        backend: str,
        use_vulkan: bool,
        threads: int,
    ) -> tuple[_CrispASRNative, int]:
        if self._native is None or self._native.lib_path != lib_path.resolve():
            self.close()
            self._native = _CrispASRNative(lib_path)

        key = (model_path.resolve(), use_vulkan, threads)
        if self._session_handle is None or self._session_key != key:
            self.close()
            self._session_handle = self._native.open_session(
                model_path,
                backend=backend,
                threads=threads,
                use_vulkan=use_vulkan,
            )
            self._session_key = key

        return self._native, self._session_handle

    def transcribe(
        self,
        audio_path: Path,
        on_progress: ProgressCallback | None = None,
    ) -> TranscriptResult:
        resolved = audio_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        lib_path = self._resolve_library()
        # Live memory check right before execution (may switch cohere-2 between Q8_0 and Q5_K)
        selection, model_path = self._resolve_model_for_run()

        spec = CRISPASR_MODEL_SPECS.get(selection.selected_model)
        backend = spec.backend if spec else "cohere_v2"
        threads = self.config.cpu_threads or default_cpu_threads()
        no_gpu = bool(self.config.crispasr_no_gpu or self.config.whisper_cpp_no_gpu)
        use_vulkan = is_crispasr_vulkan(lib_path) and not no_gpu

        started = time.perf_counter()
        pcm = decode_to_float32_16k_mono(resolved)
        duration_sec = float(pcm.size) / float(SAMPLE_RATE) if pcm.size > 0 else 0.0

        native, handle = self._ensure_session(
            lib_path,
            model_path,
            backend=backend,
            use_vulkan=use_vulkan,
            threads=threads,
        )
        native.configure_session(
            handle,
            transcript_mode=self.config.transcript_mode,
            hotwords=self.config.hotwords,
            hotwords_boost=self.config.crispasr_hotwords_boost,
        )

        chunks = split_pcm_quiet_chunks(pcm, sample_rate=SAMPLE_RATE)
        all_words: list[WordTiming] = []
        fallback_segments: list[Segment] = []
        loop_trimmed_any = False

        for start_idx, end_idx in chunks:
            offset_sec = start_idx / float(SAMPLE_RATE)
            chunk_end_sec = end_idx / float(SAMPLE_RATE)
            chunk_words, chunk_text = native.transcribe_chunk(
                handle,
                pcm[start_idx:end_idx],
                language=self.config.language,
                offset_sec=offset_sec,
            )
            if chunk_words:
                cleaned_words, trimmed = sanitize_word_repetitions(chunk_words)
                if trimmed:
                    loop_trimmed_any = True
                all_words.extend(cleaned_words)
            elif chunk_text:
                prev_end = fallback_segments[-1].end if fallback_segments else 0.0
                gap = round(max(0.0, offset_sec - prev_end), 3) if fallback_segments else 0.0
                fallback_segments.append(
                    Segment(
                        id=len(fallback_segments) + 1,
                        start=round(offset_sec, 3),
                        end=round(chunk_end_sec, 3),
                        text=chunk_text,
                        gap_from_prev=gap,
                    )
                )

            if on_progress is not None and duration_sec > 0:
                est_segs = len(build_segments_from_words(all_words)) if all_words else len(fallback_segments)
                on_progress(min(chunk_end_sec, duration_sec), duration_sec, est_segs)

        segments = build_segments_from_words(all_words) if all_words else fallback_segments
        elapsed = time.perf_counter() - started

        if not use_vulkan:
            device_label = "cpu"
        else:
            vk_devs = detect_vulkan_devices()
            device_label = f"vulkan ({vk_devs[0].name})" if vk_devs else "vulkan"

        warnings: list[str] = []
        if selection.warning:
            warnings.append(selection.warning)
        if self.config.initial_prompt and self.config.initial_prompt.strip():
            warnings.append(
                "Cohere Transcribe 2 does not support free-form '--prompt'; "
                "use '--glossary-file' or '--hotwords' for domain terms."
            )
        if loop_trimmed_any:
            warnings.append(
                "Suppressed a short repetition loop during decoding "
                "(try lowering '--hotwords-boost' if using a large glossary)."
            )
        if not segments and duration_sec > 0:
            warnings.append(
                "No speech segments were detected. Verify the recording volume or microphone input."
            )

        model_label = f"{selection.selected_model} ({model_path.name})"
        return TranscriptResult(
            source_path=resolved,
            duration_seconds=duration_sec,
            language=self.config.language or "auto",
            detected_language=self.config.language or "auto",
            language_probability=1.0,
            engine=self.name,
            model=model_label,
            compute_type="gguf",
            device=device_label,
            vad_enabled=False,
            elapsed_seconds=elapsed,
            segments=segments,
            warnings=warnings,
        )
