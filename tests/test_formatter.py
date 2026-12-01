"""Tests for timestamp- and pause-aware Markdown / JSON formatting."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sorimd.formatter import (
    FormatOptions,
    group_segments_into_paragraphs,
    render_json_document,
    render_markdown,
)
from sorimd.models import Segment, TranscriptResult


def _sample_result() -> TranscriptResult:
    segments = [
        Segment(id=1, start=1.0, end=5.0, text="안녕하세요. 오늘 주간 회의 시작하겠습니다.", gap_from_prev=0.0),
        Segment(id=2, start=5.6, end=10.2, text="첫 번째 안건은 3분기 일정입니다.", gap_from_prev=0.6),
        # 3.3s pause -> starts new timestamped paragraph, below 8s silence marker
        Segment(id=3, start=13.5, end=18.0, text="네, 일정표 기준으로 말씀드리면 다음 주 화요일 마감입니다.", gap_from_prev=3.3),
        # 12.0s long pause -> starts new paragraph AND inserts silence marker
        Segment(id=4, start=30.0, end=35.0, text="그럼 두 번째 주제로 넘어가겠습니다.", gap_from_prev=12.0),
    ]
    return TranscriptResult(
        source_path=Path("C:/recordings/2026-11-25_weekly.m4a"),
        duration_seconds=36.0,
        language="ko",
        detected_language="ko",
        language_probability=0.991,
        engine="faster-whisper",
        model="large-v3-turbo",
        compute_type="int8",
        device="cpu",
        vad_enabled=True,
        elapsed_seconds=9.5,
        segments=segments,
    )


def test_group_segments_splits_on_pause_gap() -> None:
    res = _sample_result()
    blocks = group_segments_into_paragraphs(
        res.segments, paragraph_gap_sec=2.5, max_paragraph_sec=60.0
    )
    assert len(blocks) == 3
    assert blocks[0].start == 1.0
    assert blocks[0].end == 10.2
    assert "주간 회의" in blocks[0].text and "첫 번째 안건" in blocks[0].text
    assert blocks[1].preceding_gap == 3.3
    assert blocks[2].preceding_gap == 12.0


def test_group_segments_splits_on_max_duration() -> None:
    segments = [
        Segment(id=1, start=0.0, end=35.0, text="첫 구간 발화", gap_from_prev=0.0),
        Segment(id=2, start=35.5, end=70.0, text="둘째 구간 발화", gap_from_prev=0.5),
    ]
    blocks = group_segments_into_paragraphs(
        segments, paragraph_gap_sec=2.5, max_paragraph_sec=60.0
    )
    assert len(blocks) == 2
    assert blocks[0].text == "첫 구간 발화"
    assert blocks[1].text == "둘째 구간 발화"


def test_render_markdown_paragraphs_includes_timestamps_and_silence_marker() -> None:
    res = _sample_result()
    fixed_time = datetime(2026, 11, 25, 13, 30, 0, tzinfo=timezone.utc)
    md = render_markdown(
        res,
        options=FormatOptions(
            layout="paragraphs",
            paragraph_gap_sec=2.5,
            max_paragraph_sec=60.0,
            silence_marker_sec=8.0,
        ),
        transcribed_at=fixed_time,
    )
    assert 'source_file: "2026-11-25_weekly.m4a"' in md
    assert "### [00:00:01 - 00:00:10]" in md
    assert "### [00:00:14 - 00:00:18]" in md
    assert "*(침묵 12초)*" in md
    assert "### [00:00:30 - 00:00:35]" in md


def test_render_markdown_segments_layout() -> None:
    res = _sample_result()
    md = render_markdown(
        res,
        options=FormatOptions(layout="segments", silence_marker_sec=8.0),
    )
    assert "- [00:00:01 - 00:00:05] 안녕하세요. 오늘 주간 회의 시작하겠습니다." in md
    assert "- [00:00:06 - 00:00:10] 첫 번째 안건은 3분기 일정입니다." in md
    assert "*(침묵 12초)*" in md


def test_render_json_document_structure() -> None:
    res = _sample_result()
    doc = render_json_document(res)
    assert doc["schema_version"] == 1
    assert doc["metadata"]["model"] == "large-v3-turbo"
    assert len(doc["paragraphs"]) == 3
    assert len(doc["segments"]) == 4
