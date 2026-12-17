"""Self-documenting CLI for local offline Korean Speech-to-Text (.m4a -> Markdown/JSON).

Designed so both humans and LLMs / Agent Skills can operate it directly from `--help`.
Contract:
  - When `--json` is passed, `stdout` receives ONLY valid UTF-8 JSON.
  - All progress updates, warnings, and logs are written strictly to `stderr`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import click

from sorimd import __version__
from sorimd.audio import (
    discover_audio_files,
    estimate_cpu_time_minutes,
    probe_audio,
)
from sorimd.crispasr_runtime import (
    CRISPASR_RELEASE_TAG,
    find_crispasr_library,
    install_crispasr_runtime,
    is_crispasr_vulkan,
)
from sorimd.doctor import collect_diagnostics, default_cpu_threads
from sorimd.engines import (
    AVAILABLE_ENGINES,
    ENGINE_CHOICES,
    TranscribeConfig,
    create_engine,
    resolve_engine_name,
)
from sorimd.engines.base import EngineUnavailableError, OfflineModelMissingError
from sorimd.formatter import (
    FormatOptions,
    dump_json,
    render_json_document,
    render_markdown,
)
from sorimd.models import (
    COHERE_HIGH_QUALITY_ALIAS,
    COHERE_LOW_MEM_ALIAS,
    DEFAULT_MODEL,
    LEGACY_WHISPER_DEFAULT_MODEL,
    SUPPORTED_AUDIO_EXTENSIONS,
    format_hms,
    is_crispasr_model,
    list_crispasr_model_status,
    list_ggml_model_status,
    list_model_status,
    pull_crispasr_model,
    pull_ggml_model,
    pull_model,
    resolve_crispasr_model_for_run,
)
from sorimd.power import ThreadSleepGuard
from sorimd.telemetry import (
    ProgressTracker,
    ResourceMonitor,
    format_clock,
    format_duration_short,
)
from sorimd.vulkan import (
    VULKAN_RELEASE_TAG,
    detect_vulkan_devices,
    install_whisper_cpp_vulkan,
)

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_OFFLINE_MODEL_MISSING = 3

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
    "max_content_width": 100,
}


def _emit_stdout_json(payload: dict[str, Any]) -> None:
    click.echo(json.dumps(payload, ensure_ascii=False, indent=2))


def _log(msg: str) -> None:
    click.echo(msg, err=True)


def _load_glossary_terms(glossary_file: Path | None, hotwords: str | None) -> str | None:
    terms: list[str] = []
    if glossary_file is not None:
        raw_lines = glossary_file.read_text(encoding="utf-8").splitlines()
        for line in raw_lines:
            cleaned = line.strip()
            if cleaned and not cleaned.startswith("#"):
                terms.append(cleaned)
    if hotwords:
        terms.append(hotwords.strip())
    merged = ", ".join(t for t in terms if t)
    return merged or None


@click.group(
    context_settings=CONTEXT_SETTINGS,
    epilog=(
        "\b\n"
        "LLM / AGENT WORKFLOW GUIDE:\n"
        "  1. Inspect environment & cached models:\n"
        "       sorimd doctor --json\n"
        "  2. (First run only) Install Cohere Transcribe 2 runtime (Vulkan/CPU auto) + model:\n"
        "       sorimd setup-crispasr\n"
        "  3. Check duration & estimated runtime of .m4a recordings:\n"
        "       sorimd probe meeting1.m4a meeting2.m4a --json\n"
        "  4. Transcribe 1-3 .m4a files sequentially (offline & Cohere 2 auto-RAM selection by default):\n"
        "       sorimd transcribe meeting1.m4a\n"
        "  5. Read the generated '<stem>.transcript.md' (YAML frontmatter + [HH:MM:SS] blocks)\n"
        "     and summarize/organize it with your LLM.\n\n"
        "STDOUT / STDERR CONTRACT:\n"
        "  - 'transcribe' runs offline by default (pass '--online' to allow model downloads),\n"
        "    always writes '<stem>.transcript.md' + '<stem>.transcript.json',\n"
        "    prints ONLY a single JSON run summary to stdout, and sends progress/logs to stderr.\n"
        "  - Other subcommands support '--json' for machine-readable stdout.\n"
        "  - Exit codes: 0=ok, 1=runtime error, 2=invalid input/usage, 3=model not cached (offline)."
    ),
)
@click.version_option(version=__version__, prog_name="sorimd")
def cli() -> None:
    """Local offline Korean-focused Speech-to-Text (STT) CLI for .m4a recordings.

    Runs 100% locally on Windows 11 (Intel/AMD CPU, 16GB RAM safe) without sending
    audio to external servers. Decodes .m4a natively via PyAV (no ffmpeg install needed)
    and outputs timestamp- and pause-structured Markdown ready for LLM summarization.
    """


@cli.command(
    "doctor",
    epilog=(
        "EXAMPLES:\n"
        "  sorimd doctor\n"
        "  sorimd doctor --json\n"
    ),
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Custom Hugging Face model cache directory to inspect.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output structured diagnostics as JSON to stdout.",
)
def doctor_cmd(cache_dir: Path | None, as_json: bool) -> None:
    """Check OS, CPU, RAM (16GB suitability), .m4a decoding, engines, and offline cache."""
    diag = collect_diagnostics(cache_dir=cache_dir)
    if as_json:
        _emit_stdout_json(diag)
        return

    hw = diag["hardware"]
    plat = diag["platform"]
    cache = diag["cache"]
    click.echo(f"sorimd v{__version__} environment diagnostics")
    click.echo(f"  OS / Python : {plat['system']} {plat['release']} ({plat['machine']}) / Python {plat['python']}")
    click.echo(
        f"  CPU         : {hw['physical_cores']} physical / {hw['logical_cores']} logical cores "
        f"(default threads: {hw['recommended_threads']})"
    )
    click.echo(
        f"  RAM         : {hw['total_ram_gb']} GB total / {hw['available_ram_gb']} GB available "
        f"(16GB class OK: {hw['ram_16gb_class_ok']})"
    )
    click.echo(f"  CUDA GPUs   : {hw['cuda_devices']}")
    vk_devs = hw.get("vulkan_devices", [])
    if vk_devs:
        vk_str = ", ".join(f"{d['name']} (Vulkan {d['api_version']})" for d in vk_devs)
        click.echo(f"  Vulkan GPUs : {vk_str}")
    else:
        click.echo("  Vulkan GPUs : none detected")
    click.echo(f"  PyAV (.m4a) : ready (v{diag['dependencies']['pyav_version']})")
    crisp = diag["engines"]["crispasr"]
    if crisp["ready"]:
        c_tag = "Vulkan GPU" if crisp.get("vulkan_enabled") else "CPU"
        click.echo(
            f"  crispasr    : READY [{c_tag}] ({crisp['library']}) | "
            f"q8_0={crisp['q8_0_cached']} | q5_k={crisp['q5_k_cached']} | "
            f"now_prefers={crisp['preferred_model_now']}"
        )
    else:
        click.echo("  crispasr    : not installed (run 'sorimd setup-crispasr' for default Cohere Transcribe 2)")
    wcpp = diag["engines"]["whisper-cpp"]
    if wcpp["ready"]:
        vk_tag = "Vulkan GPU" if wcpp.get("vulkan_enabled") else "CPU-only"
        click.echo(
            f"  whisper-cpp : READY [{vk_tag}] ({wcpp['binary']}) | "
            f"ggml_model={wcpp['default_model_cached']} | vad={wcpp['vad_model_cached']}"
        )
    else:
        click.echo("  whisper-cpp : not installed (optional legacy Whisper: 'sorimd setup-vulkan')")
    click.echo(f"  HF Cache    : {cache['hf_cache_dir']}")
    click.echo(
        f"  Offline     : {'READY' if cache['offline_ready'] else 'NOT READY'} "
        f"(crispasr={crisp['offline_ready']}, whisper-cpp={wcpp['offline_ready']}, "
        f"faster-whisper={cache['whisper_default_cached']})"
    )
    click.echo("\nRecommendations:")
    for rec in diag["recommendations"]:
        click.echo(f"  - {rec}")


@cli.group("models")
def models_group() -> None:
    """List local STT models (Cohere 2 / Whisper) or pre-download them for offline use."""


@models_group.command(
    "list",
    epilog=(
        "EXAMPLES:\n"
        "  sorimd models list\n"
        "  sorimd models list --json\n"
    ),
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Custom model cache directory to inspect.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output model catalog and cache status as JSON to stdout.",
)
def models_list_cmd(cache_dir: Path | None, as_json: bool) -> None:
    """Show recommended Korean models, RAM footprints, and local cache status."""
    gguf_rows = list_crispasr_model_status(cache_dir=cache_dir)
    ggml_rows = list_ggml_model_status(cache_dir=cache_dir)
    rows = list_model_status(cache_dir=cache_dir)
    if as_json:
        _emit_stdout_json(
            {
                "default_model": DEFAULT_MODEL,
                "gguf_models": gguf_rows,
                "ggml_models": ggml_rows,
                "models": rows,
            }
        )
        return

    click.echo(
        f"Recommended CrispASR / Cohere Transcribe 2.0 GGUF models (default alias: {DEFAULT_MODEL} -> Q8_0 / low-RAM Q5_K):"
    )
    for row in gguf_rows:
        status = "CACHED" if row["cached"] else "not cached"
        click.echo(
            f"  - {row['name']:<19} [{status:<10}] "
            f"~{row['approx_ram_gb']}GB RAM | {row['filename']} | {row['note']}"
        )

    click.echo("\nLegacy whisper-cpp (AMD/Intel Vulkan GPU) GGML models:")
    for row in ggml_rows:
        status = "CACHED" if row["cached"] else "not cached"
        click.echo(
            f"  - {row['name']:<19} [{status:<10}] "
            f"~{row['approx_vram_gb']}GB VRAM | {row['filename']} | {row['note']}"
        )

    click.echo("\nLegacy faster-whisper (CPU int8) models:")
    for row in rows:
        status = "CACHED" if row["cached"] else "not cached"
        click.echo(
            f"  - {row['name']:<19} [{status:<10}] "
            f"~{row['approx_ram_int8_gb']}GB RAM | "
            f"Korean: {row['korean_quality']:<8} | {row['recommended_for']}"
        )


@models_group.command(
    "pull",
    epilog=(
        "\b\n"
        "EXAMPLES:\n"
        "  sorimd models pull cohere-2              # RAM-aware (Q8_0 or Q5_K)\n"
        "  sorimd models pull cohere-2-q8_0         # High-quality 2B Q8_0 (2.3GB)\n"
        "  sorimd models pull cohere-2-q5_k         # 16GB low-memory 2B Q5_K (1.5GB)\n"
        "  sorimd models pull cohere-2-nano         # Ultra-fast 450M Nano (504MB)\n"
        "  sorimd models pull large-v3-turbo --engine whisper-cpp\n"
        "  sorimd models pull large-v3-turbo --engine faster-whisper\n"
    ),
)
@click.argument("model", default=DEFAULT_MODEL, required=False)
@click.option(
    "-e",
    "--engine",
    type=click.Choice(ENGINE_CHOICES, case_sensitive=False),
    default="auto",
    show_default=True,
    help="Target engine ('auto' picks crispasr for cohere-2* models, faster-whisper for Whisper models).",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Optional target cache directory.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output downloaded local path as JSON to stdout.",
)
def models_pull_cmd(
    model: str,
    engine: str,
    cache_dir: Path | None,
    as_json: bool,
) -> None:
    """Download a model once so subsequent runs work 100% offline."""
    target_engine = engine.lower()
    if target_engine == "auto":
        target_engine = "crispasr" if is_crispasr_model(model) else "faster-whisper"

    _log(f"Downloading model '{model}' for engine '{target_engine}' to local cache...")
    try:
        if target_engine == "crispasr":
            resolved_alias, local_path = pull_crispasr_model(model, cache_dir=cache_dir)
            if as_json:
                _emit_stdout_json(
                    {
                        "ok": True,
                        "engine": "crispasr",
                        "model": model,
                        "resolved_model": resolved_alias,
                        "local_path": str(local_path),
                    }
                )
            else:
                click.echo(f"Cached CrispASR GGUF '{resolved_alias}' at: {local_path}")
            return

        if target_engine == "whisper-cpp":
            local_path, vad_path = pull_ggml_model(model, cache_dir=cache_dir, include_vad=True)
            if as_json:
                _emit_stdout_json(
                    {
                        "ok": True,
                        "engine": "whisper-cpp",
                        "model": model,
                        "local_path": str(local_path),
                        "vad_path": str(vad_path) if vad_path else None,
                    }
                )
            else:
                click.echo(f"Cached GGML '{model}' at: {local_path}")
                if vad_path:
                    click.echo(f"Cached Silero VAD at   : {vad_path}")
            return

        local_path = pull_model(model, cache_dir=cache_dir)
    except Exception as exc:
        if as_json:
            _emit_stdout_json(
                {"ok": False, "engine": target_engine, "model": model, "error": str(exc)}
            )
        else:
            _log(f"Error: {exc}")
        sys.exit(EXIT_RUNTIME_ERROR)

    if as_json:
        _emit_stdout_json(
            {"ok": True, "engine": "faster-whisper", "model": model, "local_path": str(local_path)}
        )
    else:
        click.echo(f"Cached '{model}' at: {local_path}")


@cli.command(
    "setup-crispasr",
    epilog=(
        "\b\n"
        "WHAT IT DOES:\n"
        "  1. Downloads portable Windows x64 CrispASR runtime (crispasr.dll + ggml)\n"
        "     from CrispStrobe/CrispASR with SHA-256 verification.\n"
        "     Automatically selects Vulkan GPU build when a Vulkan GPU is detected, else CPU build.\n"
        "  2. Downloads Cohere Transcribe 2.0 GGUF model (default 'cohere-2' picks Q8_0 on\n"
        "     high-RAM PCs or Q5_K on 16GB low-memory PCs; pass '--both-quant' to cache both).\n\n"
        "EXAMPLES:\n"
        "  sorimd setup-crispasr\n"
        "  sorimd setup-crispasr --both-quant         # Cache both Q8_0 and Q5_K for seamless auto-RAM switching\n"
        "  sorimd setup-crispasr --model cohere-2-q5_k\n"
        "  sorimd setup-crispasr --cpu-only --json\n"
    ),
)
@click.option(
    "-m",
    "--model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Cohere GGUF model to download ('cohere-2' auto-picks Q8_0 or Q5_K based on RAM).",
)
@click.option(
    "--both-quant",
    is_flag=True,
    help="Download both cohere-2-q8_0 (2.3GB) and cohere-2-q5_k (1.5GB) for automatic offline RAM switching.",
)
@click.option(
    "--cpu-only",
    is_flag=True,
    help="Force portable CPU build instead of Vulkan GPU build.",
)
@click.option(
    "--skip-model",
    is_flag=True,
    help="Install only the CrispASR runtime DLL/binary without downloading GGUF weights.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output installation paths and GPU info as JSON to stdout.",
)
def setup_crispasr_cmd(
    model: str,
    both_quant: bool,
    cpu_only: bool,
    skip_model: bool,
    as_json: bool,
) -> None:
    """Install default Cohere Transcribe 2.0 runtime (CrispASR Vulkan/CPU) and GGUF model."""
    vk_devs = detect_vulkan_devices()
    prefer_vulkan: bool | None = False if cpu_only else None
    if vk_devs and not cpu_only:
        _log(
            "Detected Vulkan GPU(s): "
            + ", ".join(f"{d.name} (Vulkan {d.api_version})" for d in vk_devs)
        )
    elif cpu_only:
        _log("CPU-only mode requested (--cpu-only): installing portable CPU build.")
    else:
        _log("No Vulkan GPU reported by vulkaninfo: installing portable CPU build (7-24x realtime).")

    try:
        _log(f"Downloading & verifying CrispASR runtime ({CRISPASR_RELEASE_TAG})...")
        lib_path, variant = install_crispasr_runtime(prefer_vulkan=prefer_vulkan)
        _log(f"Installed CrispASR [{variant}] runtime -> {lib_path}")

        downloaded_models: list[dict[str, str]] = []
        if not skip_model:
            targets = (
                [COHERE_HIGH_QUALITY_ALIAS, COHERE_LOW_MEM_ALIAS]
                if both_quant
                else [model]
            )
            for target in targets:
                _log(f"Downloading Cohere Transcribe 2 GGUF model '{target}' for offline use...")
                resolved_alias, mpath = pull_crispasr_model(target)
                _log(f"Cached '{resolved_alias}' -> {mpath}")
                downloaded_models.append({"model": resolved_alias, "path": str(mpath)})
    except Exception as exc:
        if as_json:
            _emit_stdout_json({"ok": False, "error": str(exc)})
        else:
            _log(f"Error: {exc}")
        sys.exit(EXIT_RUNTIME_ERROR)

    primary_model_path = downloaded_models[0]["path"] if downloaded_models else None
    payload = {
        "ok": True,
        "release": CRISPASR_RELEASE_TAG,
        "variant": variant,
        "library_path": str(lib_path),
        "model_path": primary_model_path,
        "models": downloaded_models,
        "vulkan_devices": [d.to_dict() for d in vk_devs],
    }
    if as_json:
        _emit_stdout_json(payload)
    else:
        click.echo(f"CrispASR ({variant}) setup complete! Library: {lib_path}")
        for item in downloaded_models:
            click.echo(f"Model ready ({item['model']}): {item['path']}")
        click.echo("Run with: sorimd transcribe <file.m4a>  (uses Cohere Transcribe 2 offline by default)")


@cli.command(
    "setup-vulkan",
    epilog=(
        "\b\n"
        "WHAT IT DOES:\n"
        "  1. Downloads portable Windows x64 whisper.cpp Vulkan runtime (whisper-cli.exe + ggml-vulkan.dll)\n"
        "     compiled from official ggml-org/whisper.cpp with SHA-256 verification.\n"
        "  2. Downloads GGML model (default: ggml-large-v3-turbo-q8_0.bin) + Silero VAD model.\n"
        "  3. Works on BOTH AMD (Radeon 780M/etc.) and Intel (Iris Xe / Core Ultra Arc / 150U) iGPUs.\n\n"
        "EXAMPLES:\n"
        "  sorimd setup-vulkan\n"
        "  sorimd setup-vulkan --model large-v3-turbo-q5_0 --json\n"
    ),
)
@click.option(
    "-m",
    "--model",
    default=LEGACY_WHISPER_DEFAULT_MODEL,
    show_default=True,
    help="GGML Whisper model to download after installing Vulkan runtime.",
)
@click.option(
    "--skip-model",
    is_flag=True,
    help="Install only whisper-cli.exe + ggml-vulkan.dll without downloading a GGML model.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output installation paths and Vulkan GPU info as JSON to stdout.",
)
def setup_vulkan_cmd(model: str, skip_model: bool, as_json: bool) -> None:
    """Install portable AMD/Intel Vulkan GPU runtime (whisper.cpp) and GGML model."""
    vk_devs = detect_vulkan_devices()
    if vk_devs:
        _log(
            "Detected Vulkan GPU(s): "
            + ", ".join(f"{d.name} (Vulkan {d.api_version})" for d in vk_devs)
        )
    else:
        _log("Warning: No Vulkan GPU reported by vulkaninfo (CPU fallback will still work).")

    try:
        _log(f"Downloading & verifying whisper.cpp Vulkan runtime ({VULKAN_RELEASE_TAG})...")
        exe_path = install_whisper_cpp_vulkan()
        _log(f"Installed Vulkan runtime -> {exe_path}")

        model_path: Path | None = None
        vad_path: Path | None = None
        if not skip_model:
            _log(f"Downloading GGML model '{model}' + Silero VAD for offline use...")
            model_path, vad_path = pull_ggml_model(model, include_vad=True)
            _log(f"Cached GGML model -> {model_path}")
            if vad_path:
                _log(f"Cached Silero VAD -> {vad_path}")
    except Exception as exc:
        if as_json:
            _emit_stdout_json({"ok": False, "error": str(exc)})
        else:
            _log(f"Error: {exc}")
        sys.exit(EXIT_RUNTIME_ERROR)

    payload = {
        "ok": True,
        "release": VULKAN_RELEASE_TAG,
        "binary_path": str(exe_path),
        "model_path": str(model_path) if model_path else None,
        "vad_path": str(vad_path) if vad_path else None,
        "vulkan_devices": [d.to_dict() for d in vk_devs],
    }
    if as_json:
        _emit_stdout_json(payload)
    else:
        click.echo(f"Vulkan setup complete! Binary: {exe_path}")
        if model_path:
            click.echo(f"Model ready: {model_path}")
        click.echo("Run with: sorimd transcribe <file.m4a>  (auto-uses whisper-cpp Vulkan GPU, offline by default)")


@cli.command(
    "probe",
    epilog=(
        "\b\n"
        "EXAMPLES:\n"
        "  sorimd probe recording.m4a\n"
        "  sorimd probe ./recordings/ --model large-v3-turbo --json\n"
    ),
)
@click.argument("inputs", nargs=-1, required=True, type=click.Path(path_type=Path))
@click.option(
    "--recursive",
    is_flag=True,
    help="Scan subdirectories when a directory path is passed.",
)
@click.option(
    "-e",
    "--engine",
    type=click.Choice(ENGINE_CHOICES, case_sensitive=False),
    default="auto",
    show_default=True,
    help="Engine used for runtime estimation ('auto' picks whisper-cpp Vulkan GPU if ready).",
)
@click.option(
    "-m",
    "--model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Model used to estimate processing time.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output probed metadata and duration estimates as JSON to stdout.",
)
def probe_cmd(
    inputs: tuple[Path, ...],
    recursive: bool,
    engine: str,
    model: str,
    as_json: bool,
) -> None:
    """Inspect .m4a/audio files (duration, codec, size, estimated runtime)."""
    try:
        files = discover_audio_files(list(inputs), recursive=recursive)
    except Exception as exc:
        if as_json:
            _emit_stdout_json({"ok": False, "error": str(exc)})
        else:
            _log(f"Error: {exc}")
        sys.exit(EXIT_USAGE_ERROR)

    if not files:
        msg = f"No supported audio files found ({', '.join(SUPPORTED_AUDIO_EXTENSIONS)})."
        if as_json:
            _emit_stdout_json({"ok": False, "error": msg, "files": []})
        else:
            _log(msg)
        sys.exit(EXIT_USAGE_ERROR)

    resolved_engine = resolve_engine_name(engine, model)
    if resolved_engine == "crispasr":
        crisp_lib = find_crispasr_library()
        mode_label = (
            "Vulkan GPU"
            if (crisp_lib and is_crispasr_vulkan(crisp_lib)) or detect_vulkan_devices()
            else "CPU"
        )
    elif resolved_engine == "whisper-cpp":
        mode_label = "Vulkan GPU"
    else:
        mode_label = "CPU int8"

    items: list[dict[str, Any]] = []
    total_duration = 0.0
    for fpath in files:
        try:
            info = probe_audio(fpath)
            low_m, high_m = estimate_cpu_time_minutes(
                info.duration_seconds, model, engine_name=resolved_engine
            )
            entry = info.to_dict()
            est_obj = {
                "low": low_m,
                "high": high_m,
                "model": model,
                "engine": resolved_engine,
            }
            entry["estimated_minutes"] = est_obj
            entry["estimated_cpu_int8_minutes"] = est_obj
            entry["ok"] = True
            total_duration += info.duration_seconds
            items.append(entry)
        except Exception as exc:
            items.append({"path": str(fpath), "ok": False, "error": str(exc)})

    tot_low, tot_high = estimate_cpu_time_minutes(
        total_duration, model, engine_name=resolved_engine
    )
    tot_est = {
        "low": tot_low,
        "high": tot_high,
        "model": model,
        "engine": resolved_engine,
    }
    summary = {
        "ok": all(i.get("ok") for i in items),
        "engine": resolved_engine,
        "file_count": len(items),
        "total_duration_seconds": round(total_duration, 2),
        "total_duration_hms": format_hms(total_duration),
        "estimated_total_minutes": tot_est,
        "estimated_total_cpu_int8_minutes": tot_est,
        "files": items,
    }

    if as_json:
        _emit_stdout_json(summary)
        return

    for item in items:
        if not item.get("ok"):
            click.echo(f"[ERROR] {item['path']}: {item['error']}")
            continue
        est = item["estimated_minutes"]
        click.echo(
            f"{Path(item['path']).name} | {item['duration_hms']} | "
            f"{item['codec']} {item['sample_rate']}Hz {item['channels']}ch | "
            f"{item['size_mb']} MB | est({model} {mode_label}): ~{est['low']}-{est['high']} min"
        )
    click.echo(
        f"Total: {len(items)} file(s), {summary['total_duration_hms']} "
        f"(est ~{tot_low}-{tot_high} min sequentially via {resolved_engine})"
    )


@cli.command(
    "transcribe",
    epilog=(
        "\b\n"
        "OUTPUT FILES & STDOUT:\n"
        "  For each '<name>.m4a', always writes both:\n"
        "    - '<name>.transcript.md'   (YAML frontmatter + timestamped text for LLM summarization)\n"
        "    - '<name>.transcript.json' (all segments, gaps, and confidence metadata)\n"
        "  Prints a machine-readable JSON run summary to stdout; banner, ETA, progress, and logs go to stderr.\n\n"
        "TIMESTAMPS, PAUSES & INTERRUPTIONS (NO DIARIZATION):\n"
        "  - '--layout paragraphs' (default): groups speech into [HH:MM:SS - HH:MM:SS] blocks.\n"
        "    Splits whenever silence >= '--paragraph-gap' (2.5s) or block >= '--max-paragraph-sec' (60s).\n"
        "    Inserts '*(침묵 N초)*' when pauses exceed '--silence-marker-sec' (8s).\n"
        "  - '--layout segments': emits every individual speech segment with exact [HH:MM:SS - HH:MM:SS]\n"
        "    timestamps (useful for fast back-and-forth exchanges or brief interruptions).\n\n"
        "EXAMPLES:\n"
        "  # 1) Korean meeting .m4a (offline by default; Cohere Transcribe 2 with auto-RAM Q8_0/Q5_K):\n"
        "  sorimd transcribe meeting.m4a\n\n"
        "  # 2) Up to 3 recordings sequentially with domain jargon hints:\n"
        "  sorimd transcribe rec1.m4a rec2.m4a rec3.m4a -o ./transcripts \\\n"
        "    --glossary-file ./glossary.txt --hotwords \"Kubernetes, RAG, OKR\"\n\n"
        "  # 3) Explicit 16GB low-memory or ultra-fast Nano model:\n"
        "  sorimd transcribe meeting.m4a --model cohere-2-q5_k\n"
        "  sorimd transcribe meeting.m4a --model cohere-2-nano\n\n"
        "  # 4) Legacy Whisper Vulkan or allow automatic model download:\n"
        "  sorimd transcribe meeting.m4a --model large-v3-turbo\n"
        "  sorimd transcribe meeting.m4a --online\n\n"
        "EXIT CODES:\n"
        "  0 = All files succeeded (or skipped via --skip-existing)\n"
        "  1 = Runtime / transcription error (partial results preserved on disk)\n"
        "  2 = Invalid arguments or no audio files found\n"
        "  3 = Requested model is not cached locally (run 'sorimd setup-crispasr' or pass '--online')"
    ),
)
@click.argument("inputs", nargs=-1, required=True, type=click.Path(path_type=Path))
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Directory to write transcript files. Default: same folder as each input file.",
)
@click.option(
    "--recursive",
    is_flag=True,
    help="Scan subdirectories when a directory path is passed.",
)
@click.option(
    "-e",
    "--engine",
    type=click.Choice(ENGINE_CHOICES, case_sensitive=False),
    default="auto",
    show_default=True,
    help="STT engine ('auto' uses crispasr for cohere-2*, whisper-cpp/faster-whisper for Whisper models).",
)
@click.option(
    "-m",
    "--model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Model alias (cohere-2, cohere-2-q8_0, cohere-2-q5_k, cohere-2-nano, large-v3-turbo, ...) or local path.",
)
@click.option(
    "-l",
    "--language",
    default="ko",
    show_default=True,
    help="Spoken language code (e.g. 'ko', 'en'). Pass 'auto' for automatic detection.",
)
@click.option(
    "--layout",
    type=click.Choice(["paragraphs", "segments", "plain"], case_sensitive=False),
    default="paragraphs",
    show_default=True,
    help="Markdown structure: timestamped pause-aware paragraphs, per-segment lines, or plain text.",
)
@click.option(
    "--paragraph-gap",
    type=float,
    default=2.5,
    show_default=True,
    help="Silence gap (seconds) that triggers a new timestamped paragraph block.",
)
@click.option(
    "--max-paragraph-sec",
    type=float,
    default=60.0,
    show_default=True,
    help="Max seconds in one paragraph before inserting a fresh [HH:MM:SS] anchor.",
)
@click.option(
    "--silence-marker-sec",
    type=float,
    default=8.0,
    show_default=True,
    help="Insert '*(침묵 N초)*' marker for pauses >= N seconds (0 disables).",
)
@click.option(
    "--prompt",
    "initial_prompt",
    default=None,
    help="Short context/topic hint (e.g. '클라우드 인프라 주간 회의') to improve Korean accuracy.",
)
@click.option(
    "--hotwords",
    default=None,
    help="Comma- or space-separated domain terms, acronyms, or proper nouns to boost.",
)
@click.option(
    "--glossary-file",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=None,
    help="UTF-8 text file of domain terms (one per line, '#' comments ignored) merged into hotwords.",
)
@click.option(
    "--vad/--no-vad",
    "vad_filter",
    default=True,
    show_default=True,
    help="Enable Silero VAD to strip silences and prevent Korean Whisper hallucinations.",
)
@click.option(
    "--vad-min-silence-ms",
    type=int,
    default=500,
    show_default=True,
    help="Minimum silence duration (ms) for VAD segment splitting.",
)
@click.option(
    "--condition-on-previous/--no-condition-on-previous",
    default=False,
    show_default=True,
    help="Disabled by default to stop repetition loops on 1-2h recordings.",
)
@click.option(
    "--beam-size",
    type=int,
    default=5,
    show_default=True,
    help="Beam search size (5 = higher quality, 1 = faster draft).",
)
@click.option(
    "--device",
    type=click.Choice(["cpu", "auto", "cuda"], case_sensitive=False),
    default="cpu",
    show_default=True,
    help="Compute device for faster-whisper ('cpu' is predictable on Intel/AMD laptops).",
)
@click.option(
    "--compute-type",
    type=click.Choice(["int8", "auto", "float16", "float32"], case_sensitive=False),
    default="int8",
    show_default=True,
    help="Quantization precision ('int8' uses ~1.8GB RAM for large-v3-turbo, safe on 16GB RAM).",
)
@click.option(
    "--threads",
    type=int,
    default=0,
    show_default=True,
    help="CPU threads (0 = auto physical cores capped at 8).",
)
@click.option(
    "--offline/--online",
    default=True,
    show_default=True,
    help="Strict offline mode by default (zero network calls; exit code 3 if model is not cached). Pass '--online' to allow automatic model download.",
)
@click.option(
    "--cache-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Custom local model cache directory.",
)
@click.option(
    "--skip-existing/--overwrite",
    default=True,
    show_default=True,
    help="Skip files whose '<stem>.transcript.md' already exists (safe for retries).",
)
@click.option(
    "--no-frontmatter",
    is_flag=True,
    help="Omit YAML metadata frontmatter from the generated Markdown file.",
)
@click.option(
    "--whisper-cpp-bin",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="[whisper-cpp engine] Path to whisper-cli executable.",
)
@click.option(
    "--whisper-cpp-vad-model",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="[whisper-cpp engine] Path to GGML Silero VAD model (.bin).",
)
@click.option(
    "--no-gpu",
    "whisper_cpp_no_gpu",
    is_flag=True,
    help="[crispasr / whisper-cpp] Force CPU execution instead of Vulkan GPU.",
)
@click.option(
    "--crispasr-lib",
    type=click.Path(path_type=Path),
    default=None,
    help="[crispasr engine] Path to crispasr.dll or directory containing CrispASR runtime.",
)
@click.option(
    "--transcript-mode",
    type=click.Choice(["verbatim", "clean"], case_sensitive=False),
    default="verbatim",
    show_default=True,
    help="[crispasr / Cohere 2] Transcript style: verbatim (default) or clean (drops fillers).",
)
@click.option(
    "--hotwords-boost",
    type=float,
    default=1.0,
    show_default=True,
    help="[crispasr / Cohere 2] Conservative logit boost for --hotwords/--glossary-file (default 1.0 avoids loops).",
)
def transcribe_cmd(
    inputs: tuple[Path, ...],
    output_dir: Path | None,
    recursive: bool,
    engine: str,
    model: str,
    language: str,
    layout: str,
    paragraph_gap: float,
    max_paragraph_sec: float,
    silence_marker_sec: float,
    initial_prompt: str | None,
    hotwords: str | None,
    glossary_file: Path | None,
    vad_filter: bool,
    vad_min_silence_ms: int,
    condition_on_previous: bool,
    beam_size: int,
    device: str,
    compute_type: str,
    threads: int,
    offline: bool,
    cache_dir: Path | None,
    skip_existing: bool,
    no_frontmatter: bool,
    whisper_cpp_bin: Path | None,
    whisper_cpp_vad_model: Path | None,
    whisper_cpp_no_gpu: bool,
    crispasr_lib: Path | None,
    transcript_mode: str,
    hotwords_boost: float,
) -> None:
    """Transcribe 1 or more .m4a/audio files locally to timestamped Markdown + JSON.

    Files are processed sequentially in a single-model queue to keep peak memory
    under ~2.5GB on 16GB RAM laptops even when processing 3 long recordings in a row.
    """
    try:
        audio_files = discover_audio_files(list(inputs), recursive=recursive)
    except Exception as exc:
        _log(f"Error: {exc}")
        _emit_stdout_json({"ok": False, "exit_code": EXIT_USAGE_ERROR, "error": str(exc)})
        sys.exit(EXIT_USAGE_ERROR)

    if not audio_files:
        msg = f"No supported audio files found ({', '.join(SUPPORTED_AUDIO_EXTENSIONS)})."
        _log(msg)
        _emit_stdout_json(
            {"ok": False, "exit_code": EXIT_USAGE_ERROR, "error": msg, "results": []}
        )
        sys.exit(EXIT_USAGE_ERROR)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    merged_hotwords = _load_glossary_terms(glossary_file, hotwords)
    lang_param = None if language.strip().lower() == "auto" else language.strip()

    config = TranscribeConfig(
        model=model,
        language=lang_param,
        device=device.lower(),
        compute_type=compute_type.lower(),
        cpu_threads=threads,
        beam_size=beam_size,
        vad_filter=vad_filter,
        vad_min_silence_ms=vad_min_silence_ms,
        condition_on_previous_text=condition_on_previous,
        initial_prompt=initial_prompt,
        hotwords=merged_hotwords,
        offline=offline,
        cache_dir=cache_dir,
        whisper_cpp_bin=whisper_cpp_bin,
        whisper_cpp_vad_model=whisper_cpp_vad_model,
        whisper_cpp_no_gpu=whisper_cpp_no_gpu,
        crispasr_lib=crispasr_lib,
        crispasr_no_gpu=whisper_cpp_no_gpu,
        transcript_mode=transcript_mode.lower(),
        crispasr_hotwords_boost=hotwords_boost,
    )

    fmt_options = FormatOptions(
        layout=layout.lower(),  # type: ignore[arg-type]
        paragraph_gap_sec=paragraph_gap,
        max_paragraph_sec=max_paragraph_sec,
        silence_marker_sec=silence_marker_sec,
        include_frontmatter=not no_frontmatter,
    )

    requested_engine = engine.lower()
    resolved_engine = resolve_engine_name(
        requested_engine,
        model,
        cache_dir=cache_dir,
        whisper_cpp_bin=whisper_cpp_bin,
        no_gpu=whisper_cpp_no_gpu,
    )

    stt_engine = create_engine(resolved_engine, config)
    monitor = ResourceMonitor()
    effective_threads = threads if threads > 0 else default_cpu_threads()
    results_payload: list[dict[str, Any]] = []
    exit_code = EXIT_OK

    total_files = len(audio_files)
    start_res = monitor.sample()
    pre_selection = (
        resolve_crispasr_model_for_run(model, cache_dir=cache_dir, offline=offline)
        if resolved_engine == "crispasr"
        else None
    )
    resolved_model_name = pre_selection.selected_model if pre_selection else model
    if resolved_engine == "crispasr":
        crisp_lib_found = find_crispasr_library(crispasr_lib)
        display_device = (
            "cpu"
            if whisper_cpp_no_gpu or (crisp_lib_found and not is_crispasr_vulkan(crisp_lib_found))
            else "vulkan"
        )
        display_compute = "gguf"
    elif resolved_engine == "whisper-cpp":
        display_device = "cpu" if whisper_cpp_no_gpu else "vulkan"
        display_compute = "ggml"
    else:
        display_device = device.lower()
        display_compute = compute_type.lower()

    engine_label = (
        f"{resolved_engine} (auto)" if requested_engine == "auto" else resolved_engine
    )
    model_banner = (
        f"{model} -> {resolved_model_name} ({pre_selection.reason})"
        if pre_selection and pre_selection.selected_model != model
        else model
    )
    vad_banner = (
        "OFF (native 35s chunking)"
        if resolved_engine == "crispasr"
        else f"{'ON' if vad_filter else 'OFF'} (min_silence={vad_min_silence_ms}ms)"
    )
    _log(f"=== sorimd v{__version__} ===")
    _log(
        f"  Engine   : {engine_label} [device={display_device}, compute={display_compute}, "
        f"threads={effective_threads}]"
    )
    _log(
        f"  Model    : {model_banner} | Language: {language} | "
        f"VAD: {vad_banner} | Offline: {'ON' if offline else 'OFF'}"
    )
    if resolved_engine == "crispasr":
        _log(
            f"  Layout   : {layout.lower()} (gap={paragraph_gap}s, max={max_paragraph_sec}s, "
            f"silence_marker={silence_marker_sec}s) | Mode: {transcript_mode.lower()}"
        )
    else:
        _log(
            f"  Layout   : {layout.lower()} (gap={paragraph_gap}s, max={max_paragraph_sec}s, "
            f"silence_marker={silence_marker_sec}s) | Beam: {beam_size}"
        )
    if initial_prompt or merged_hotwords:
        _log(
            f"  Hints    : prompt={'set' if initial_prompt else 'none'} | "
            f"hotwords={'set' if merged_hotwords else 'none'}"
        )
    _log(f"  Queue    : {total_files} file(s) | {start_res.format_compact()}")

    sleep_guard = ThreadSleepGuard()
    sleep_guard.acquire()
    try:
        for file_idx, audio_path in enumerate(audio_files, start=1):
            target_dir = output_dir.resolve() if output_dir else audio_path.parent
            md_path = target_dir / f"{audio_path.stem}.transcript.md"
            json_path = target_dir / f"{audio_path.stem}.transcript.json"

            if skip_existing and md_path.is_file():
                _log(f"[{file_idx}/{total_files}] Skipping (already exists): {md_path}")
                results_payload.append(
                    {
                        "status": "skipped",
                        "source_path": str(audio_path),
                        "markdown_path": str(md_path),
                        "json_path": str(json_path) if json_path.is_file() else None,
                    }
                )
                continue

            probed_duration = 0.0
            probed_desc = ""
            try:
                audio_info = probe_audio(audio_path)
                probed_duration = audio_info.duration_seconds
                size_mb = round(audio_info.size_bytes / (1024 * 1024), 1)
                probed_desc = f" ({format_hms(probed_duration)}, {audio_info.codec}, {size_mb} MB)"
            except Exception:
                probed_duration = 0.0

            tracker = ProgressTracker(
                probed_duration,
                resolved_model_name,
                monitor=monitor,
                engine_name=resolved_engine,
            )
            init_est = tracker.initial_estimate()
            open_res = monitor.sample()

            _log(f"[{file_idx}/{total_files}] Opening '{audio_path.name}'{probed_desc}")
            if probed_duration > 0:
                _log(f"  Initial est : {init_est.format_summary()}")
            _log(f"  Resources   : {open_res.format_compact()}")

            last_reported_pct = -5.0
            last_reported_mono = time.monotonic()

            def _progress(pos_sec: float, dur_sec: float, seg_count: int) -> None:
                nonlocal last_reported_pct, last_reported_mono
                if dur_sec > 0 and tracker.duration_seconds <= 0:
                    tracker.duration_seconds = dur_sec
                if tracker.duration_seconds <= 0:
                    return
                now_mono = time.monotonic()
                pct = min(100.0, (pos_sec / tracker.duration_seconds) * 100.0)
                if pct >= last_reported_pct + 5.0 or (now_mono - last_reported_mono) >= 15.0:
                    last_reported_pct = pct
                    last_reported_mono = now_mono
                    snap = tracker.update(pos_sec, seg_count)
                    _log(f"  {snap.format_line()}")

            try:
                transcript = stt_engine.transcribe(audio_path, on_progress=_progress)
                if resolved_engine == "crispasr" and getattr(stt_engine, "last_selection", None):
                    sel = stt_engine.last_selection
                    resolved_model_name = sel.selected_model
                    _log(f"  RAM select  : {sel.selected_model} ({sel.reason})")
                for warn_msg in transcript.warnings:
                    _log(f"  Warning     : {warn_msg}")
                md_content = render_markdown(transcript, options=fmt_options)
                md_path.write_text(md_content, encoding="utf-8")

                json_doc = render_json_document(transcript, options=fmt_options)
                json_path.write_text(dump_json(json_doc), encoding="utf-8")

                meta = transcript.to_metadata_dict()
                done_res = monitor.sample()
                _log(
                    f"  Done at {format_clock(tracker.now())} in "
                    f"{format_duration_short(meta['elapsed_seconds'])} "
                    f"(RTF {meta['realtime_factor']}x, {meta['segment_count']} segs, "
                    f"{meta['char_count']} chars) | {done_res.format_compact()}"
                )
                _log(f"  Saved -> {md_path}")
                _log(f"  Saved -> {json_path}")
                results_payload.append(
                    {
                        "status": "ok",
                        "source_path": str(audio_path),
                        "markdown_path": str(md_path),
                        "json_path": str(json_path),
                        "initial_estimate": init_est.to_dict() if probed_duration > 0 else None,
                        "resources_at_end": done_res.to_dict(),
                        "metadata": meta,
                    }
                )
            except OfflineModelMissingError as exc:
                _log(f"Error (offline): {exc}")
                results_payload.append(
                    {
                        "status": "error",
                        "error_type": "offline_model_missing",
                        "source_path": str(audio_path),
                        "error": str(exc),
                    }
                )
                exit_code = EXIT_OFFLINE_MODEL_MISSING
                break
            except EngineUnavailableError as exc:
                _log(f"Error (engine unavailable): {exc}")
                results_payload.append(
                    {
                        "status": "error",
                        "error_type": "engine_unavailable",
                        "source_path": str(audio_path),
                        "error": str(exc),
                    }
                )
                exit_code = EXIT_RUNTIME_ERROR
                break
            except Exception as exc:
                _log(f"Error transcribing '{audio_path.name}': {exc}")
                results_payload.append(
                    {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "source_path": str(audio_path),
                        "error": str(exc),
                    }
                )
                exit_code = EXIT_RUNTIME_ERROR
    finally:
        sleep_guard.release()
        close_fn = getattr(stt_engine, "close", None)
        if callable(close_fn):
            close_fn()

    summary = {
        "ok": exit_code == EXIT_OK,
        "exit_code": exit_code,
        "engine": resolved_engine,
        "engine_requested": requested_engine,
        "model": model,
        "resolved_model": resolved_model_name,
        "language": language,
        "device": display_device,
        "compute_type": display_compute,
        "threads": effective_threads,
        "vad_enabled": False if resolved_engine == "crispasr" else vad_filter,
        "layout": layout,
        "offline": offline,
        "total_files": total_files,
        "succeeded": sum(1 for r in results_payload if r["status"] == "ok"),
        "skipped": sum(1 for r in results_payload if r["status"] == "skipped"),
        "failed": sum(1 for r in results_payload if r["status"] == "error"),
        "resources": monitor.sample().to_dict(),
        "results": results_payload,
    }

    _emit_stdout_json(summary)

    if exit_code != EXIT_OK:
        sys.exit(exit_code)


@cli.command(
    "gui",
    epilog=(
        "\b\n"
        "EXAMPLES:\n"
        "  sorimd gui\n"
        "  sorimd gui --engine whisper-cpp --output-dir ./recordings\n"
    ),
)
@click.option(
    "-e",
    "--engine",
    type=click.Choice(["auto", *AVAILABLE_ENGINES], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Initial engine ('auto' picks crispasr for cohere-2*, whisper-cpp/faster-whisper for Whisper).",
)
@click.option(
    "-m",
    "--model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Initial STT model selected in the GUI (default: cohere-2).",
)
@click.option(
    "-l",
    "--language",
    default="ko",
    show_default=True,
    help="Initial spoken language selected in the GUI.",
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Initial output folder for recorded .m4a and generated transcripts.",
)
@click.option(
    "--offline/--online",
    default=True,
    show_default=True,
    help="Start GUI with strict offline mode checked.",
)
def gui_cmd(
    engine: str,
    model: str,
    language: str,
    output_dir: Path | None,
    offline: bool,
) -> None:
    """Launch a simple Windows GUI to record .m4a and run local STT in one flow."""
    from sorimd.gui import launch_gui

    launch_gui(
        engine=engine.lower(),
        model=model,
        language=language,
        output_dir=output_dir,
        offline=offline,
    )


def main() -> None:
    """Console script entry point."""
    cli(prog_name="sorimd")


if __name__ == "__main__":
    main()
