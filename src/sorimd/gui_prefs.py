"""Persistent GUI preferences, recording-list helpers, and paired file renaming."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

from sorimd.models import DEFAULT_MODEL, SUPPORTED_AUDIO_EXTENSIONS
from sorimd.vulkan import get_sorimd_home

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def get_default_recordings_dir() -> Path:
    """Return a clean cross-platform default folder (~/Recordings), avoiding OneDrive-synced Documents."""
    return (Path.home() / "Recordings").resolve()


def get_prefs_path() -> Path:
    return get_sorimd_home() / "gui-prefs.json"


@dataclass(slots=True)
class GuiPreferences:
    """User-facing GUI settings persisted across launches."""

    engine: str = "auto"
    model: str = DEFAULT_MODEL
    language: str = "ko"
    offline: bool = True
    auto_stt: bool = True
    output_dir: str = ""
    glossary_file: str = ""
    context_file: str = ""
    prompt: str = ""
    device_name: str = ""
    capture_loopback: bool = False
    loopback_device_name: str = ""

    def resolved_output_dir(self) -> Path:
        if self.output_dir.strip():
            return Path(self.output_dir).expanduser().resolve()
        return get_default_recordings_dir()


def load_gui_prefs(prefs_path: Path | None = None) -> GuiPreferences:
    path = prefs_path or get_prefs_path()
    prefs = GuiPreferences()
    if not path.is_file():
        return prefs
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for field_name in (
                "engine",
                "model",
                "language",
                "offline",
                "auto_stt",
                "output_dir",
                "glossary_file",
                "context_file",
                "prompt",
                "device_name",
                "capture_loopback",
                "loopback_device_name",
            ):
                if field_name in data:
                    setattr(prefs, field_name, data[field_name])
    except Exception:
        pass
    return prefs


def save_gui_prefs(prefs: GuiPreferences, prefs_path: Path | None = None) -> Path:
    path = prefs_path or get_prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(prefs), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def sanitize_stem(new_name: str) -> str:
    """Validate and clean a new recording filename stem (extension stripped if provided)."""
    cleaned = new_name.strip()
    if not cleaned:
        raise ValueError("파일 이름을 입력해 주세요.")
    # Strip known audio extension if user typed it
    low = cleaned.lower()
    for ext in SUPPORTED_AUDIO_EXTENSIONS:
        if low.endswith(ext):
            cleaned = cleaned[: -len(ext)].strip()
            break
    if not cleaned:
        raise ValueError("유효한 파일 이름을 입력해 주세요.")
    if _INVALID_FILENAME_CHARS.search(cleaned) or cleaned in (".", ".."):
        raise ValueError('파일 이름에 사용할 수 없는 문자가 포함되어 있습니다: < > : " / \\ | ? *')
    return cleaned


def rename_recording_and_transcripts(audio_path: Path, new_name: str) -> dict[str, Any]:
    """Rename an audio file AND its sibling .transcript.md / .transcript.json together."""
    src = audio_path.expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {audio_path}")

    new_stem = sanitize_stem(new_name)
    dst = src.with_name(f"{new_stem}{src.suffix}")
    if dst == src:
        return {"audio_path": src, "markdown_path": None, "json_path": None, "changed": False}
    if dst.exists():
        raise FileExistsError(f"같은 이름의 파일이 이미 존재합니다: {dst.name}")

    old_md = src.with_name(f"{src.stem}.transcript.md")
    old_json = src.with_name(f"{src.stem}.transcript.json")
    new_md = src.with_name(f"{new_stem}.transcript.md")
    new_json = src.with_name(f"{new_stem}.transcript.json")

    if old_md.is_file() and new_md.exists():
        raise FileExistsError(f"같은 이름의 전사 파일이 이미 존재합니다: {new_md.name}")
    if old_json.is_file() and new_json.exists():
        raise FileExistsError(f"같은 이름의 JSON 파일이 이미 존재합니다: {new_json.name}")

    src.rename(dst)
    moved_md: Path | None = None
    moved_json: Path | None = None
    if old_md.is_file():
        old_md.rename(new_md)
        moved_md = new_md
    if old_json.is_file():
        old_json.rename(new_json)
        moved_json = new_json

    return {
        "audio_path": dst,
        "markdown_path": moved_md,
        "json_path": moved_json,
        "changed": True,
    }


def list_recordings_in_dir(directory: Path) -> list[dict[str, Any]]:
    """Return audio recordings in `directory` sorted newest-first with STT status."""
    folder = directory.expanduser().resolve()
    if not folder.is_dir():
        return []

    rows: list[dict[str, Any]] = []
    for p in folder.iterdir():
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue
        stat = p.stat()
        md_path = folder / f"{p.stem}.transcript.md"
        json_path = folder / f"{p.stem}.transcript.json"
        rows.append(
            {
                "path": p,
                "name": p.name,
                "stem": p.stem,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "mtime": stat.st_mtime,
                "has_transcript": md_path.is_file(),
                "markdown_path": md_path if md_path.is_file() else None,
                "json_path": json_path if json_path.is_file() else None,
            }
        )
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    return rows
