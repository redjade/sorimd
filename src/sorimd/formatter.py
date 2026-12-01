"""Timestamp- and pause-aware Markdown / JSON transcript formatting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import Any, Literal

from sorimd.models import Segment, TranscriptResult, format_hms

LayoutMode = Literal["paragraphs", "segments", "plain"]


@dataclass(slots=True)
class FormatOptions:
    """Controls how raw STT segments are structured for reading and LLM processing."""

    layout: LayoutMode = "paragraphs"
    paragraph_gap_sec: float = 2.5
    max_paragraph_sec: float = 60.0
    silence_marker_sec: float = 8.0
    include_frontmatter: bool = True


@dataclass(slots=True)
class ParagraphBlock:
    """A time-bounded group of consecutive speech segments."""

    start: float
    end: float
    preceding_gap: float = 0.0
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())


def group_segments_into_paragraphs(
    segments: list[Segment],
    paragraph_gap_sec: float = 2.5,
    max_paragraph_sec: float = 60.0,
) -> list[ParagraphBlock]:
    """Group consecutive segments using silence gaps and max duration anchors.

    - A pause >= paragraph_gap_sec starts a new timestamped block (naturally captures
      speaker turns, Q&A pauses, and topic transitions without diarization).
    - A block spanning >= max_paragraph_sec is also split so 1-2h lectures retain
      regular timestamp anchors every ~1 minute.
    """
    blocks: list[ParagraphBlock] = []
    current: ParagraphBlock | None = None

    for seg in segments:
        cleaned = seg.text.strip()
        if not cleaned:
            continue

        if current is None:
            current = ParagraphBlock(
                start=seg.start,
                end=seg.end,
                preceding_gap=seg.gap_from_prev,
                segments=[seg],
            )
            continue

        gap = round(max(0.0, seg.start - current.end), 3)
        block_span = seg.end - current.start

        should_split = (
            (paragraph_gap_sec > 0 and gap >= paragraph_gap_sec)
            or (max_paragraph_sec > 0 and block_span > max_paragraph_sec)
        )

        if should_split:
            blocks.append(current)
            current = ParagraphBlock(
                start=seg.start,
                end=seg.end,
                preceding_gap=gap,
                segments=[seg],
            )
        else:
            current.segments.append(seg)
            current.end = max(current.end, seg.end)

    if current is not None:
        blocks.append(current)

    return blocks


def _yaml_escape(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _render_frontmatter(
    result: TranscriptResult,
    options: FormatOptions,
    timestamp_iso: str,
) -> str:
    meta = result.to_metadata_dict()
    lines = [
        "---",
        f"source_file: {_yaml_escape(meta['source_file'])}",
        f"duration_seconds: {meta['duration_seconds']}",
        f"duration_hms: {_yaml_escape(meta['duration_hms'])}",
        f"language: {_yaml_escape(meta['language'])}",
        f"detected_language: {_yaml_escape(meta['detected_language'])}",
        f"language_probability: {meta['language_probability']}",
        f"engine: {_yaml_escape(meta['engine'])}",
        f"model: {_yaml_escape(meta['model'])}",
        f"compute_type: {_yaml_escape(meta['compute_type'])}",
        f"vad_enabled: {'true' if meta['vad_enabled'] else 'false'}",
        f"layout: {_yaml_escape(options.layout)}",
        f"segment_count: {meta['segment_count']}",
        f"char_count: {meta['char_count']}",
        f"elapsed_seconds: {meta['elapsed_seconds']}",
        f"transcribed_at: {_yaml_escape(timestamp_iso)}",
        "---",
    ]
    return "\n".join(lines)


def _format_silence_marker(gap_seconds: float) -> str:
    secs = int(round(gap_seconds))
    if secs >= 60:
        mins, rem = divmod(secs, 60)
        if rem:
            return f"*(침묵 {mins}분 {rem}초)*"
        return f"*(침묵 {mins}분)*"
    return f"*(침묵 {secs}초)*"


def render_markdown(
    result: TranscriptResult,
    options: FormatOptions | None = None,
    transcribed_at: datetime | None = None,
) -> str:
    """Render a TranscriptResult as LLM-friendly Markdown with timestamp anchors."""
    opts = options or FormatOptions()
    now_iso = (transcribed_at or datetime.now().astimezone()).isoformat(
        timespec="seconds"
    )

    parts: list[str] = []
    if opts.include_frontmatter:
        parts.append(_render_frontmatter(result, opts, now_iso))

    title = result.source_path.stem
    parts.append(f"# {title}")

    if not result.segments:
        parts.append("*(감지된 음성이 없습니다.)*")
        return "\n\n".join(parts) + "\n"

    if opts.layout == "paragraphs":
        blocks = group_segments_into_paragraphs(
            result.segments,
            paragraph_gap_sec=opts.paragraph_gap_sec,
            max_paragraph_sec=opts.max_paragraph_sec,
        )
        for idx, block in enumerate(blocks):
            if (
                idx > 0
                and opts.silence_marker_sec > 0
                and block.preceding_gap >= opts.silence_marker_sec
            ):
                parts.append(_format_silence_marker(block.preceding_gap))
            header = f"### [{format_hms(block.start)} - {format_hms(block.end)}]"
            parts.append(f"{header}\n{block.text}")

    elif opts.layout == "segments":
        seg_lines: list[str] = []
        for idx, seg in enumerate(result.segments):
            cleaned = seg.text.strip()
            if not cleaned:
                continue
            if (
                idx > 0
                and opts.silence_marker_sec > 0
                and seg.gap_from_prev >= opts.silence_marker_sec
            ):
                seg_lines.append("")
                seg_lines.append(_format_silence_marker(seg.gap_from_prev))
                seg_lines.append("")
            seg_lines.append(
                f"- [{format_hms(seg.start)} - {format_hms(seg.end)}] {cleaned}"
            )
        parts.append("\n".join(seg_lines))

    elif opts.layout == "plain":
        blocks = group_segments_into_paragraphs(
            result.segments,
            paragraph_gap_sec=opts.paragraph_gap_sec,
            max_paragraph_sec=opts.max_paragraph_sec,
        )
        for block in blocks:
            parts.append(block.text)
    else:
        raise ValueError(f"Unsupported layout: {opts.layout}")

    return "\n\n".join(parts) + "\n"


def render_json_document(
    result: TranscriptResult,
    options: FormatOptions | None = None,
    transcribed_at: datetime | None = None,
) -> dict[str, Any]:
    """Build a structured JSON-serializable transcript payload."""
    opts = options or FormatOptions()
    now_iso = (transcribed_at or datetime.now().astimezone()).isoformat(
        timespec="seconds"
    )
    blocks = group_segments_into_paragraphs(
        result.segments,
        paragraph_gap_sec=opts.paragraph_gap_sec,
        max_paragraph_sec=opts.max_paragraph_sec,
    )
    return {
        "schema_version": 1,
        "transcribed_at": now_iso,
        "metadata": result.to_metadata_dict(),
        "paragraphs": [
            {
                "start": round(b.start, 2),
                "end": round(b.end, 2),
                "start_hms": format_hms(b.start),
                "end_hms": format_hms(b.end),
                "preceding_gap": round(b.preceding_gap, 2),
                "text": b.text,
            }
            for b in blocks
        ],
        "segments": [s.to_dict() for s in result.segments],
    }


def dump_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
