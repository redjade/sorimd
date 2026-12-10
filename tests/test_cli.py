"""Tests for the self-documenting CLI contract, JSON stdout, and batch transcription."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from click.testing import CliRunner
import pytest

from sorimd import cli as cli_module
from sorimd.engines.base import OfflineModelMissingError, ProgressCallback, TranscribeConfig
from sorimd.models import Segment, TranscriptResult
from tests.test_audio import create_synthetic_m4a


class _StubEngine:
    name = "faster-whisper"

    def __init__(self, config: TranscribeConfig) -> None:
        self.config = config
        self.calls: list[Path] = []

    def transcribe(
        self,
        audio_path: Path,
        on_progress: ProgressCallback | None = None,
    ) -> TranscriptResult:
        if self.config.offline and self.config.model == "missing-offline-model":
            raise OfflineModelMissingError("Model missing in offline cache")
        self.calls.append(audio_path)
        if on_progress:
            on_progress(1.0, 2.0, 1)
            on_progress(2.0, 2.0, 2)
        return TranscriptResult(
            source_path=audio_path,
            duration_seconds=2.0,
            language=self.config.language or "auto",
            detected_language="ko",
            language_probability=0.99,
            engine=self.name,
            model=self.config.model,
            compute_type=self.config.compute_type,
            device=self.config.device,
            vad_enabled=self.config.vad_filter,
            elapsed_seconds=0.12,
            segments=[
                Segment(id=1, start=0.0, end=1.0, text=f"{audio_path.stem} 첫 문장입니다.", gap_from_prev=0.0),
                Segment(id=2, start=10.5, end=12.0, text="긴 침묵 후 두 번째 문장입니다.", gap_from_prev=9.5),
            ],
        )


def test_help_is_self_documenting_for_llms() -> None:
    runner = CliRunner()
    top = runner.invoke(cli_module.cli, ["--help"])
    assert top.exit_code == 0
    assert "LLM / AGENT WORKFLOW GUIDE" in top.output
    assert "Exit codes:" in top.output
    assert "transcribe" in top.output

    sub = runner.invoke(cli_module.cli, ["transcribe", "--help"])
    assert sub.exit_code == 0
    assert "--offline" in sub.output
    assert "--paragraph-gap" in sub.output
    assert "--hotwords" in sub.output
    assert "EXIT CODES:" in sub.output

    gui_help = runner.invoke(cli_module.cli, ["gui", "--help"])
    assert gui_help.exit_code == 0
    assert "--output-dir" in gui_help.output
    assert "--model" in gui_help.output


def test_doctor_and_models_json_output() -> None:
    runner = CliRunner()

    doc_res = runner.invoke(cli_module.cli, ["doctor", "--json"])
    assert doc_res.exit_code == 0
    doc_payload = json.loads(doc_res.output)
    assert doc_payload["ok"] is True
    assert doc_payload["dependencies"]["m4a_decode_ready"] is True
    assert "total_ram_gb" in doc_payload["hardware"]

    mod_res = runner.invoke(cli_module.cli, ["models", "list", "--json"])
    assert mod_res.exit_code == 0
    mod_payload = json.loads(mod_res.output)
    assert mod_payload["default_model"] == "cohere-2"
    assert any(m["name"] == "cohere-2-q8_0" for m in mod_payload["gguf_models"])
    assert any(m["name"] == "cohere-2-q5_k" for m in mod_payload["gguf_models"])
    assert any(m["name"] == "large-v3-turbo" for m in mod_payload["models"])


def test_probe_real_m4a_json(tmp_path: Path) -> None:
    m4a = create_synthetic_m4a(tmp_path / "meeting.m4a", duration_sec=1.5)
    runner = CliRunner()
    res = runner.invoke(cli_module.cli, ["probe", str(m4a), "--json"])
    assert res.exit_code == 0
    payload = json.loads(res.output)
    assert payload["ok"] is True
    assert payload["file_count"] == 1
    assert payload["files"][0]["codec"] == "aac"


def test_transcribe_batch_skip_glossary_and_clean_json_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1 = create_synthetic_m4a(tmp_path / "m1.m4a", duration_sec=1.0)
    f2 = create_synthetic_m4a(tmp_path / "m2.m4a", duration_sec=1.0)
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("# comment\nKubernetes\nRAG\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    captured_configs: list[TranscribeConfig] = []

    def _fake_create_engine(engine_name: str, config: TranscribeConfig) -> Any:
        captured_configs.append(config)
        return _StubEngine(config)

    monkeypatch.setattr(cli_module, "create_engine", _fake_create_engine)

    runner = CliRunner()
    res = runner.invoke(
        cli_module.cli,
        [
            "transcribe",
            str(f1),
            str(f2),
            "-o",
            str(out_dir),
            "--glossary-file",
            str(glossary),
            "--hotwords",
            "OKR",
        ],
    )
    assert res.exit_code == 0
    # transcribe always emits a single JSON summary to stdout and logs to stderr
    payload = json.loads(res.stdout)
    assert payload["ok"] is True
    assert payload["offline"] is True
    assert payload["succeeded"] == 2
    assert payload["skipped"] == 0
    assert payload["model"] == "cohere-2"
    assert payload["language"] == "ko"
    assert "resources" in payload
    assert "Model    : cohere-2" in res.stderr
    assert "Language: ko" in res.stderr
    assert "Initial est :" in res.stderr
    assert "ETA " in res.stderr
    assert "CPU " in res.stderr
    assert captured_configs[0].hotwords == "Kubernetes, RAG, OKR"

    md1 = out_dir / "m1.transcript.md"
    json1 = out_dir / "m1.transcript.json"
    assert md1.is_file()
    assert json1.is_file()
    md_text = md1.read_text(encoding="utf-8")
    assert "*(침묵 10초)*" in md_text
    assert "### [00:00:00 - 00:00:01]" in md_text

    # Re-run with default --skip-existing should skip both files
    res2 = runner.invoke(
        cli_module.cli,
        ["transcribe", str(f1), str(f2), "-o", str(out_dir)],
    )
    assert res2.exit_code == 0
    payload2 = json.loads(res2.stdout)
    assert payload2["succeeded"] == 0
    assert payload2["skipped"] == 2


def test_offline_missing_model_exits_with_code_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f1 = create_synthetic_m4a(tmp_path / "m1.m4a", duration_sec=0.5)
    monkeypatch.setattr(
        cli_module,
        "create_engine",
        lambda name, cfg: _StubEngine(cfg),
    )
    runner = CliRunner()
    # Offline is default -> should exit with code 3 even without passing --offline
    res = runner.invoke(
        cli_module.cli,
        [
            "transcribe",
            str(f1),
            "--model",
            "missing-offline-model",
        ],
    )
    assert res.exit_code == cli_module.EXIT_OFFLINE_MODEL_MISSING
    payload = json.loads(res.stdout)
    assert payload["ok"] is False
    assert payload["offline"] is True
    assert payload["exit_code"] == 3

    # Passing --online disables strict offline mode
    res_online = runner.invoke(
        cli_module.cli,
        [
            "transcribe",
            str(f1),
            "--model",
            "missing-offline-model",
            "--online",
        ],
    )
    assert res_online.exit_code == 0
    payload_online = json.loads(res_online.stdout)
    assert payload_online["ok"] is True
    assert payload_online["offline"] is False


def test_is_model_cached_passes_allow_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sorimd import models as models_module

    snapshot_dir = tmp_path / "snap"
    snapshot_dir.mkdir()
    (snapshot_dir / "model.bin").write_bytes(b"ct2")
    captured: dict[str, Any] = {}

    def _fake_snapshot_download(**kwargs: Any) -> str:
        captured.update(kwargs)
        return str(snapshot_dir)

    monkeypatch.setattr(models_module, "snapshot_download", _fake_snapshot_download)
    assert models_module.is_model_cached("large-v3-turbo") is True
    assert captured["local_files_only"] is True
    assert captured["allow_patterns"] == list(models_module.MODEL_ALLOW_PATTERNS)
