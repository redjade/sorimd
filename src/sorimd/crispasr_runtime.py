"""Managed CrispASR runtime (crispasr.dll + Vulkan/CPU ggml) discovery & installation."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shutil
import tempfile
import urllib.request
import zipfile

from sorimd.vulkan import detect_vulkan_devices, get_sorimd_home

# Official CrispStrobe/CrispASR v0.8.58 portable Windows x64 releases (MIT license)
CRISPASR_RELEASE_TAG = "v0.8.58"

CRISPASR_VULKAN_ZIP_NAME = "crispasr-windows-x86_64-vulkan.zip"
CRISPASR_VULKAN_ZIP_URL = (
    "https://github.com/CrispStrobe/CrispASR/releases/download/"
    f"{CRISPASR_RELEASE_TAG}/{CRISPASR_VULKAN_ZIP_NAME}"
)
CRISPASR_VULKAN_SHA256 = (
    "cdace76940ead94b0a44eae2ab36123dd8705f493f6003ac7e82e88cb0796c11"
)

CRISPASR_CPU_ZIP_NAME = "crispasr-windows-x86_64-cpu.zip"
CRISPASR_CPU_ZIP_URL = (
    "https://github.com/CrispStrobe/CrispASR/releases/download/"
    f"{CRISPASR_RELEASE_TAG}/{CRISPASR_CPU_ZIP_NAME}"
)
CRISPASR_CPU_SHA256 = (
    "f106a1a8a776df11e1515008fde40eb0543f277872068ae2bd97657ebbf92de9"
)


def get_managed_crispasr_dir() -> Path:
    """Return the managed cache folder where sorimd installs crispasr.dll & ggml DLLs."""
    return get_sorimd_home() / "crispasr"


def _library_filename() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return "crispasr.dll"
    if sys_name == "Darwin":
        return "libcrispasr.dylib"
    return "libcrispasr.so"


def _resolve_lib_from_candidate(candidate: Path) -> Path | None:
    resolved = candidate.expanduser().resolve()
    if resolved.is_file():
        return resolved
    if resolved.is_dir():
        for name in (_library_filename(), "crispasr.dll", "libcrispasr.so", "libcrispasr.dylib"):
            direct = resolved / name
            if direct.is_file():
                return direct
            # Also handle nested archive extraction layout
            for nested in sorted(resolved.glob(f"*/{name}")):
                if nested.is_file():
                    return nested
    return None


def find_crispasr_library(explicit_path: Path | None = None) -> Path | None:
    """Locate crispasr shared library via explicit arg, env var, managed cache, or PATH."""
    if explicit_path is not None:
        return _resolve_lib_from_candidate(explicit_path)

    for env_key in ("SORIMD_CRISPASR_LIB", "SORIMD_CRISPASR_DIR"):
        raw = os.environ.get(env_key)
        if raw:
            found = _resolve_lib_from_candidate(Path(raw))
            if found is not None:
                return found

    managed = _resolve_lib_from_candidate(get_managed_crispasr_dir())
    if managed is not None:
        return managed

    for exe_name in ("crispasr", "crispasr.exe"):
        exe_found = shutil.which(exe_name)
        if exe_found:
            sibling = _resolve_lib_from_candidate(Path(exe_found).resolve().parent)
            if sibling is not None:
                return sibling

    return None


def is_crispasr_vulkan(lib_path: Path) -> bool:
    """Return True if the CrispASR runtime directory contains the ggml Vulkan backend."""
    parent = lib_path.parent
    return any(
        (parent / name).is_file()
        for name in ("ggml-vulkan.dll", "libggml-vulkan.so", "libggml-vulkan.dylib")
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def install_crispasr_runtime(
    target_dir: Path | None = None,
    *,
    prefer_vulkan: bool | None = None,
    zip_url: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[Path, str]:
    """Download, SHA-256 verify, and extract portable Windows x64 CrispASR runtime.

    When `prefer_vulkan` is None, automatically chooses the Vulkan GPU build if
    `vulkaninfo` reports a Vulkan GPU, otherwise installs the portable CPU build
    (important because CrispASR's Windows Vulkan build requires a Vulkan driver).

    Returns `(library_path, variant)` where variant is `"vulkan"` or `"cpu"`.
    """
    if prefer_vulkan is None:
        use_vulkan = bool(detect_vulkan_devices())
    else:
        use_vulkan = prefer_vulkan

    variant = "vulkan" if use_vulkan else "cpu"
    url = zip_url or (CRISPASR_VULKAN_ZIP_URL if use_vulkan else CRISPASR_CPU_ZIP_URL)
    zip_name = CRISPASR_VULKAN_ZIP_NAME if use_vulkan else CRISPASR_CPU_ZIP_NAME
    sha_expected = (
        expected_sha256
        if expected_sha256 is not None
        else (
            (CRISPASR_VULKAN_SHA256 if use_vulkan else CRISPASR_CPU_SHA256)
            if zip_url is None
            else None
        )
    )

    dest = (target_dir or get_managed_crispasr_dir()).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    # Clear stale ggml-vulkan.dll when switching from vulkan -> cpu build in the same folder
    if not use_vulkan:
        stale_vk = dest / "ggml-vulkan.dll"
        if stale_vk.is_file():
            stale_vk.unlink()

    with tempfile.TemporaryDirectory(prefix="sorimd-crispasr-dl-") as tmp_str:
        tmp = Path(tmp_str)
        zip_path = tmp / zip_name
        urllib.request.urlretrieve(url, str(zip_path))

        if sha_expected:
            actual_hash = _sha256_file(zip_path)
            if actual_hash != sha_expected.lower():
                raise RuntimeError(
                    f"SHA-256 mismatch for {zip_name}: "
                    f"expected {sha_expected.lower()}, got {actual_hash}"
                )

        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                filename = Path(member.filename).name
                if not filename:
                    continue
                target_file = dest / filename
                with zf.open(member, "r") as src, target_file.open("wb") as out:
                    shutil.copyfileobj(src, out)

    lib_path = dest / _library_filename()
    if not lib_path.is_file():
        lib_path = dest / "crispasr.dll"
    if not lib_path.is_file():
        raise RuntimeError(f"Extraction succeeded but crispasr library not found in {dest}")
    if use_vulkan and not is_crispasr_vulkan(lib_path):
        raise RuntimeError(f"ggml-vulkan.dll missing in {dest}")

    return lib_path, variant
