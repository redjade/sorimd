"""Vulkan GPU detection and managed whisper.cpp (Vulkan) runtime installation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from typing import Any

# Official ggml-org/whisper.cpp v1.9.5 compiled on Windows x64 GitHub Actions with
# -DGGML_VULKAN=ON -DGGML_NATIVE=OFF (portable across AMD & Intel CPUs/iGPUs)
VULKAN_RELEASE_TAG = "vulkan-v1.9.5"
VULKAN_ZIP_NAME = "whisper-vulkan-win-x64-v1.9.5.zip"
VULKAN_ZIP_URL = (
    "https://github.com/alexbayd12/konspekt-whisper-vulkan/releases/download/"
    f"{VULKAN_RELEASE_TAG}/{VULKAN_ZIP_NAME}"
)
VULKAN_SHA256_URL = f"{VULKAN_ZIP_URL}.sha256"


@dataclass(frozen=True, slots=True)
class VulkanDeviceInfo:
    """Detected Vulkan GPU device."""

    name: str
    api_version: str
    device_type: str
    driver_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "api_version": self.api_version,
            "device_type": self.device_type,
            "driver_name": self.driver_name,
        }


def get_sorimd_home() -> Path:
    """Return managed cache root for sorimd (whisper.cpp runtime & GGML models)."""
    override = os.environ.get("SORIMD_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".cache" / "sorimd").resolve()


def get_managed_whisper_cpp_dir() -> Path:
    return get_sorimd_home() / "whisper-cpp"


def detect_vulkan_devices() -> list[VulkanDeviceInfo]:
    """Probe Vulkan-capable GPUs (AMD/Intel/NVIDIA) via Windows vulkaninfo."""
    vulkaninfo = shutil.which("vulkaninfo")
    if not vulkaninfo:
        return []
    try:
        proc = subprocess.run(
            [vulkaninfo, "--summary"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
    except Exception:
        return []

    output = proc.stdout or ""
    devices: list[VulkanDeviceInfo] = []
    # Split on GPU0:, GPU1:, etc.
    blocks = re.split(r"(?m)^GPU\d+:\s*$", output)
    for block in blocks[1:]:
        name_m = re.search(r"deviceName\s*=\s*(.+)", block)
        api_m = re.search(r"apiVersion\s*=\s*([\d.]+)", block)
        type_m = re.search(r"deviceType\s*=\s*(\S+)", block)
        drv_m = re.search(r"driverName\s*=\s*(.+)", block)
        if name_m:
            devices.append(
                VulkanDeviceInfo(
                    name=name_m.group(1).strip(),
                    api_version=api_m.group(1).strip() if api_m else "unknown",
                    device_type=type_m.group(1).strip() if type_m else "UNKNOWN",
                    driver_name=drv_m.group(1).strip() if drv_m else "",
                )
            )
    return devices


def find_whisper_cpp_binary(explicit_path: Path | None = None) -> Path | None:
    """Locate whisper-cli.exe via explicit arg, env var, managed cache, or PATH."""
    if explicit_path is not None:
        candidate = explicit_path.expanduser().resolve()
        return candidate if candidate.is_file() else None

    env_bin = os.environ.get("SORIMD_WHISPER_CPP_BIN")
    if env_bin:
        candidate = Path(env_bin).expanduser().resolve()
        if candidate.is_file():
            return candidate

    managed = get_managed_whisper_cpp_dir() / "whisper-cli.exe"
    if managed.is_file():
        return managed

    for name in ("whisper-cli", "whisper-cli.exe", "whisper-cpp"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    return None


def is_vulkan_binary(binary_path: Path) -> bool:
    """Return True if ggml-vulkan.dll sits alongside the whisper-cli binary."""
    return (binary_path.parent / "ggml-vulkan.dll").is_file()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def install_whisper_cpp_vulkan(
    target_dir: Path | None = None,
    *,
    zip_url: str = VULKAN_ZIP_URL,
    sha256_url: str | None = VULKAN_SHA256_URL,
) -> Path:
    """Download, SHA-256 verify, and extract portable Windows x64 Vulkan whisper-cli."""
    dest = (target_dir or get_managed_whisper_cpp_dir()).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sorimd-vk-dl-") as tmp_str:
        tmp = Path(tmp_str)
        zip_path = tmp / VULKAN_ZIP_NAME

        urllib.request.urlretrieve(zip_url, str(zip_path))

        if sha256_url:
            sha_path = tmp / f"{VULKAN_ZIP_NAME}.sha256"
            urllib.request.urlretrieve(sha256_url, str(sha_path))
            expected_line = sha_path.read_text(encoding="utf-8").strip()
            expected_hash = expected_line.split()[0].lower()
            actual_hash = _sha256_file(zip_path)
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"SHA-256 mismatch for {VULKAN_ZIP_NAME}: "
                    f"expected {expected_hash}, got {actual_hash}"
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

    exe = dest / "whisper-cli.exe"
    if not exe.is_file():
        raise RuntimeError(f"Extraction succeeded but whisper-cli.exe not found in {dest}")
    if not (dest / "ggml-vulkan.dll").is_file():
        raise RuntimeError(f"ggml-vulkan.dll missing in {dest}")
    return exe
