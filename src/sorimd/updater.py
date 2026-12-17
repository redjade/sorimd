"""App version, local git repo / uv-tool update check, and runtime/model status helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.request
from typing import Any

from sorimd import __version__
from sorimd.crispasr_runtime import (
    CRISPASR_RELEASE_TAG,
    find_crispasr_library,
    is_crispasr_vulkan,
)
from sorimd.models import (
    COHERE_HIGH_QUALITY_ALIAS,
    COHERE_LOW_MEM_ALIAS,
    COHERE_NANO_ALIAS,
    choose_preferred_cohere_variant,
    find_cached_crispasr_model,
)
from sorimd.vulkan import detect_vulkan_devices

GITHUB_REPO_OWNER = "redjade"
GITHUB_REPO_NAME = "sorimd"
GITHUB_REPO_URL = f"https://github.com/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}.git"
GITHUB_MAIN_ZIP_URL = f"https://github.com/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/archive/refs/heads/main.zip"
GITHUB_RAW_PYPROJECT_URL = (
    f"https://raw.githubusercontent.com/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/main/pyproject.toml"
)
GITHUB_LATEST_COMMIT_API = (
    f"https://api.github.com/repos/{GITHUB_REPO_OWNER}/{GITHUB_REPO_NAME}/commits/main"
)


@dataclass(frozen=True, slots=True)
class InstallContext:
    """Detected installation mode: local git repository vs installed package (uv tool/pip)."""

    mode: str  # "git-repo" or "installed"
    version: str
    repo_root: Path | None = None
    branch: str | None = None
    commit_short: str | None = None
    dirty: bool = False


@dataclass(frozen=True, slots=True)
class UpdateCheckResult:
    """Result of an explicit online check against GitHub main."""

    ok: bool
    up_to_date: bool | None
    local_version: str
    remote_version: str | None
    local_commit: str | None
    remote_commit: str | None
    behind_count: int | None
    summary: str
    can_auto_update: bool
    error: str | None = None


def _run_git(repo_root: Path, args: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def find_local_repo_root(start_path: Path | None = None) -> Path | None:
    """Return the local sorimd git repository root if running directly from a source checkout."""
    probe = (start_path or Path(__file__).resolve()).resolve()
    candidates = [probe, *probe.parents]
    for parent in candidates[:6]:
        if (parent / ".git").exists() and (parent / "pyproject.toml").is_file():
            try:
                text = (parent / "pyproject.toml").read_text(encoding="utf-8", errors="ignore")
                if 'name = "sorimd"' in text:
                    return parent
            except OSError:
                continue
    return None


def detect_install_context(start_path: Path | None = None) -> InstallContext:
    """Inspect whether sorimd is running from a local git repo or an installed tool env."""
    repo_root = find_local_repo_root(start_path)
    if repo_root is None:
        return InstallContext(mode="installed", version=__version__)

    branch: str | None = None
    commit_short: str | None = None
    dirty = False
    try:
        br = _run_git(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"], timeout=5.0)
        if br.returncode == 0:
            branch = br.stdout.strip() or None
        sha = _run_git(repo_root, ["rev-parse", "--short", "HEAD"], timeout=5.0)
        if sha.returncode == 0:
            commit_short = sha.stdout.strip() or None
        st = _run_git(repo_root, ["status", "--porcelain"], timeout=5.0)
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except Exception:
        pass

    return InstallContext(
        mode="git-repo",
        version=__version__,
        repo_root=repo_root,
        branch=branch,
        commit_short=commit_short,
        dirty=dirty,
    )


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", raw)
    return tuple(int(x) for x in nums) if nums else (0,)


def _fetch_remote_version_and_commit(timeout: float = 10.0) -> tuple[str | None, str | None]:
    remote_ver: str | None = None
    remote_sha: str | None = None

    req1 = urllib.request.Request(
        GITHUB_RAW_PYPROJECT_URL,
        headers={"User-Agent": f"sorimd/{__version__}"},
    )
    with urllib.request.urlopen(req1, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
        m = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
        if m:
            remote_ver = m.group(1).strip()

    try:
        req2 = urllib.request.Request(
            GITHUB_LATEST_COMMIT_API,
            headers={"User-Agent": f"sorimd/{__version__}", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req2, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            sha = str(data.get("sha", "")).strip()
            if sha:
                remote_sha = sha[:7]
    except Exception:
        pass

    return remote_ver, remote_sha


def check_for_updates(ctx: InstallContext | None = None) -> UpdateCheckResult:
    """Explicitly check whether local sorimd is up-to-date against origin/GitHub main.

    Network access ONLY happens when the user explicitly triggers this check.
    """
    info = ctx or detect_install_context()

    if info.mode == "git-repo" and info.repo_root is not None:
        try:
            fetch = _run_git(info.repo_root, ["fetch", "--quiet", "origin"], timeout=20.0)
            if fetch.returncode != 0:
                err_txt = (fetch.stderr or fetch.stdout or "git fetch failed").strip()
                return UpdateCheckResult(
                    ok=False,
                    up_to_date=None,
                    local_version=info.version,
                    remote_version=None,
                    local_commit=info.commit_short,
                    remote_commit=None,
                    behind_count=None,
                    summary=f"원격 저장소 확인 실패: {err_txt[:120]}",
                    can_auto_update=False,
                    error=err_txt,
                )

            upstream = f"origin/{info.branch}" if info.branch and info.branch != "HEAD" else "origin/main"
            rev_check = _run_git(info.repo_root, ["rev-parse", "--short", upstream], timeout=5.0)
            if rev_check.returncode != 0:
                upstream = "origin/main"
                rev_check = _run_git(info.repo_root, ["rev-parse", "--short", upstream], timeout=5.0)
            remote_sha = rev_check.stdout.strip() if rev_check.returncode == 0 else None

            cnt = _run_git(info.repo_root, ["rev-list", "--count", f"HEAD..{upstream}"], timeout=5.0)
            behind = int(cnt.stdout.strip()) if cnt.returncode == 0 and cnt.stdout.strip().isdigit() else 0

            ahead_proc = _run_git(info.repo_root, ["rev-list", "--count", f"{upstream}..HEAD"], timeout=5.0)
            ahead = (
                int(ahead_proc.stdout.strip())
                if ahead_proc.returncode == 0 and ahead_proc.stdout.strip().isdigit()
                else 0
            )

            if behind == 0:
                extra = f" (로컬 앞섬 +{ahead})" if ahead > 0 else ""
                dirty_note = " · 수정 중 파일 있음" if info.dirty else ""
                return UpdateCheckResult(
                    ok=True,
                    up_to_date=True,
                    local_version=info.version,
                    remote_version=info.version,
                    local_commit=info.commit_short,
                    remote_commit=remote_sha,
                    behind_count=0,
                    summary=f"최신 상태입니다 ✓ (v{info.version}, {info.commit_short or ''}{extra}{dirty_note})",
                    can_auto_update=False,
                )

            dirty_warn = " (로컬 수정 파일이 있어 자동 pull 대신 수동 정리 권장)" if info.dirty else ""
            return UpdateCheckResult(
                ok=True,
                up_to_date=False,
                local_version=info.version,
                remote_version=None,
                local_commit=info.commit_short,
                remote_commit=remote_sha,
                behind_count=behind,
                summary=(
                    f"업데이트 가능: origin 대비 {behind}개 커밋 뒤처짐 "
                    f"({info.commit_short} → {remote_sha}){dirty_warn}"
                ),
                can_auto_update=not info.dirty,
            )
        except Exception as exc:
            return UpdateCheckResult(
                ok=False,
                up_to_date=None,
                local_version=info.version,
                remote_version=None,
                local_commit=info.commit_short,
                remote_commit=None,
                behind_count=None,
                summary=f"업데이트 확인 오류: {exc}",
                can_auto_update=False,
                error=str(exc),
            )

    # Installed tool / package mode -> compare against GitHub main pyproject.toml
    try:
        remote_ver, remote_sha = _fetch_remote_version_and_commit()
        if not remote_ver:
            return UpdateCheckResult(
                ok=False,
                up_to_date=None,
                local_version=info.version,
                remote_version=None,
                local_commit=None,
                remote_commit=remote_sha,
                behind_count=None,
                summary="GitHub에서 최신 버전을 읽지 못했습니다.",
                can_auto_update=False,
                error="version parse failed",
            )
        is_latest = _parse_version_tuple(info.version) >= _parse_version_tuple(remote_ver)
        sha_txt = f" ({remote_sha})" if remote_sha else ""
        if is_latest:
            return UpdateCheckResult(
                ok=True,
                up_to_date=True,
                local_version=info.version,
                remote_version=remote_ver,
                local_commit=None,
                remote_commit=remote_sha,
                behind_count=0,
                summary=f"최신 버전입니다 ✓ (v{info.version}{sha_txt})",
                can_auto_update=False,
            )
        return UpdateCheckResult(
            ok=True,
            up_to_date=False,
            local_version=info.version,
            remote_version=remote_ver,
            local_commit=None,
            remote_commit=remote_sha,
            behind_count=None,
            summary=f"새 버전 있음: v{info.version} → v{remote_ver}{sha_txt}",
            can_auto_update=True,
        )
    except Exception as exc:
        return UpdateCheckResult(
            ok=False,
            up_to_date=None,
            local_version=info.version,
            remote_version=None,
            local_commit=None,
            remote_commit=None,
            behind_count=None,
            summary=f"업데이트 확인 실패 (오프라인/방화벽?): {exc}",
            can_auto_update=False,
            error=str(exc),
        )


def apply_update(ctx: InstallContext | None = None) -> tuple[bool, str]:
    """Apply an update for either local git repo (`git pull --ff-only` + `uv sync`) or uv tool."""
    info = ctx or detect_install_context()
    if info.mode == "git-repo" and info.repo_root is not None:
        if info.dirty:
            return False, "로컬 저장소에 커밋되지 않은 수정 파일이 있어 자동 업데이트를 중단했습니다."
        pull = _run_git(info.repo_root, ["pull", "--ff-only"], timeout=60.0)
        if pull.returncode != 0:
            err = (pull.stderr or pull.stdout or "git pull failed").strip()
            return False, f"git pull 실패: {err}"
        sync = subprocess.run(
            ["uv", "sync"],
            cwd=str(info.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180.0,
        )
        if sync.returncode != 0:
            err = (sync.stderr or sync.stdout or "uv sync failed").strip()
            return False, f"git pull 완료, 그러나 uv sync 실패: {err}"
        return True, "로컬 저장소 업데이트(git pull + uv sync) 완료! 앱을 재시작하면 반영됩니다."

    # Installed tool mode: prefer git URL if git exists, else zip URL
    has_git = subprocess.run(["git", "--version"], capture_output=True).returncode == 0 if _has_cmd("git") else False
    target_url = GITHUB_REPO_URL if has_git else GITHUB_MAIN_ZIP_URL
    cmd = ["uv", "tool", "install", "--force", "--reinstall", "--python", "3.13", target_url]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240.0,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "uv tool install failed").strip()
        return False, f"업데이트 실패: {err}"
    return True, "sorimd 최신 버전 설치 완료! 앱을 재시작하면 반영됩니다."


def _has_cmd(name: str) -> bool:
    import shutil

    return shutil.which(name) is not None


def collect_gui_status_snapshot() -> dict[str, Any]:
    """Fast offline snapshot of app install mode, CrispASR runtime, and Cohere model cache."""
    install = detect_install_context()
    vk_devs = detect_vulkan_devices()
    lib_path = find_crispasr_library()
    vk_enabled = bool(lib_path and is_crispasr_vulkan(lib_path))
    preferred, ram_reason, tot_gb, avail_gb = choose_preferred_cohere_variant()

    models_cached = {
        COHERE_HIGH_QUALITY_ALIAS: find_cached_crispasr_model(COHERE_HIGH_QUALITY_ALIAS) is not None,
        COHERE_LOW_MEM_ALIAS: find_cached_crispasr_model(COHERE_LOW_MEM_ALIAS) is not None,
        COHERE_NANO_ALIAS: find_cached_crispasr_model(COHERE_NANO_ALIAS) is not None,
    }

    return {
        "install": install,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "vulkan_devices": [d.name for d in vk_devs],
        "crispasr_release": CRISPASR_RELEASE_TAG,
        "crispasr_ready": lib_path is not None,
        "crispasr_vulkan": vk_enabled,
        "crispasr_lib": str(lib_path) if lib_path else None,
        "preferred_model": preferred,
        "ram_reason": ram_reason,
        "total_ram_gb": tot_gb,
        "available_ram_gb": avail_gb,
        "models_cached": models_cached,
    }
