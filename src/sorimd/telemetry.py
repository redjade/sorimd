"""Live ETA estimation and CPU/RAM resource monitoring for CLI and GUI."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import time
from typing import Any

import psutil

from sorimd.audio import estimate_cpu_time_minutes


def format_duration_short(seconds: float) -> str:
    """Format seconds into a compact human-readable duration (e.g. '14m 20s', '1h 02m 10s')."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_clock(dt: datetime) -> str:
    """Format a wall-clock timestamp as HH:MM:SS."""
    return dt.strftime("%H:%M:%S")


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    """Point-in-time CPU and RAM telemetry."""

    cpu_percent: float
    proc_rss_mb: float
    sys_ram_used_gb: float
    sys_ram_total_gb: float
    sys_ram_percent: float

    @property
    def proc_rss_gb(self) -> float:
        return round(self.proc_rss_mb / 1024.0, 2)

    def format_compact(self) -> str:
        return (
            f"CPU {self.cpu_percent:4.1f}% | "
            f"App RAM {self.proc_rss_gb:.2f}GB "
            f"(Sys {self.sys_ram_used_gb:.1f}/{self.sys_ram_total_gb:.1f}GB, "
            f"{self.sys_ram_percent:.0f}%)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_percent": round(self.cpu_percent, 1),
            "proc_rss_mb": round(self.proc_rss_mb, 1),
            "proc_rss_gb": self.proc_rss_gb,
            "sys_ram_used_gb": round(self.sys_ram_used_gb, 2),
            "sys_ram_total_gb": round(self.sys_ram_total_gb, 2),
            "sys_ram_percent": round(self.sys_ram_percent, 1),
        }


class ResourceMonitor:
    """Lightweight non-blocking psutil CPU/RAM sampler."""

    def __init__(self) -> None:
        self._proc = psutil.Process()
        # Prime non-blocking CPU percent counters so subsequent reads are accurate
        psutil.cpu_percent(interval=None)

    def sample(self) -> ResourceSnapshot:
        cpu_pct = float(psutil.cpu_percent(interval=None))
        rss_bytes = int(self._proc.memory_info().rss)
        try:
            for child in self._proc.children(recursive=True):
                try:
                    rss_bytes += int(child.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        vm = psutil.virtual_memory()
        return ResourceSnapshot(
            cpu_percent=cpu_pct,
            proc_rss_mb=rss_bytes / (1024 * 1024),
            sys_ram_used_gb=(vm.total - vm.available) / (1024**3),
            sys_ram_total_gb=vm.total / (1024**3),
            sys_ram_percent=float(vm.percent),
        )


@dataclass(frozen=True, slots=True)
class InitialEstimate:
    """Estimated runtime and wall-clock completion window shown before inference starts."""

    duration_seconds: float
    model_name: str
    low_seconds: float
    mid_seconds: float
    high_seconds: float
    started_at: datetime
    eta_low: datetime
    eta_mid: datetime
    eta_high: datetime

    def format_summary(self) -> str:
        return (
            f"~{format_duration_short(self.mid_seconds)} "
            f"(range {format_duration_short(self.low_seconds)} ~ {format_duration_short(self.high_seconds)}) | "
            f"ETA ~{format_clock(self.eta_mid)} "
            f"({format_clock(self.eta_low)} ~ {format_clock(self.eta_high)})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_seconds": round(self.duration_seconds, 2),
            "model": self.model_name,
            "est_low_seconds": round(self.low_seconds, 1),
            "est_mid_seconds": round(self.mid_seconds, 1),
            "est_high_seconds": round(self.high_seconds, 1),
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "eta_low": format_clock(self.eta_low),
            "eta_mid": format_clock(self.eta_mid),
            "eta_high": format_clock(self.eta_high),
        }


@dataclass(frozen=True, slots=True)
class ProgressSnapshot:
    """Live transcription progress with remaining time, wall-clock ETA, and resource usage."""

    pos_seconds: float
    duration_seconds: float
    percent: float
    segment_count: int
    elapsed_seconds: float
    remaining_seconds: float
    eta: datetime
    effective_rtf: float
    resources: ResourceSnapshot

    def format_line(self) -> str:
        from sorimd.models import format_hms

        return (
            f"progress: {self.percent:5.1f}% "
            f"({format_hms(self.pos_seconds)} / {format_hms(self.duration_seconds)}, "
            f"{self.segment_count} segs) | "
            f"elapsed {format_duration_short(self.elapsed_seconds)} | "
            f"rem ~{format_duration_short(self.remaining_seconds)} | "
            f"ETA {format_clock(self.eta)} | "
            f"{self.resources.format_compact()}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos_seconds": round(self.pos_seconds, 2),
            "duration_seconds": round(self.duration_seconds, 2),
            "percent": round(self.percent, 1),
            "segment_count": self.segment_count,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "remaining_seconds": round(self.remaining_seconds, 2),
            "eta": format_clock(self.eta),
            "eta_iso": self.eta.isoformat(timespec="seconds"),
            "effective_rtf": round(self.effective_rtf, 3),
            "resources": self.resources.to_dict(),
        }


class ProgressTracker:
    """Tracks initial estimate, live smoothed remaining time, wall-clock ETA, and resources."""

    def __init__(
        self,
        duration_seconds: float,
        model_name: str,
        monitor: ResourceMonitor | None = None,
        now_fn: Any = None,
        monotonic_fn: Any = None,
        engine_name: str = "faster-whisper",
    ) -> None:
        self.duration_seconds = max(0.0, float(duration_seconds))
        self.model_name = model_name
        self.engine_name = engine_name
        self.monitor = monitor or ResourceMonitor()
        self._now_fn = now_fn or (lambda: datetime.now().astimezone())
        self._monotonic_fn = monotonic_fn or time.monotonic

        self.started_at: datetime = self._now_fn()
        self._start_mono: float = float(self._monotonic_fn())

        low_min, high_min = estimate_cpu_time_minutes(
            self.duration_seconds, model_name, engine_name=engine_name
        )
        self._low_sec = low_min * 60.0
        self._high_sec = high_min * 60.0
        # Weighted slightly toward the lower-middle side (e.g. ~0.33 RTF for large-v3-turbo)
        self._mid_sec = (self._low_sec * 0.65) + (self._high_sec * 0.35)
        self._prior_rtf = (
            self._mid_sec / self.duration_seconds if self.duration_seconds > 0 else 0.33
        )

    def now(self) -> datetime:
        return self._now_fn()

    def initial_estimate(self) -> InitialEstimate:
        now = self.started_at
        return InitialEstimate(
            duration_seconds=self.duration_seconds,
            model_name=self.model_name,
            low_seconds=self._low_sec,
            mid_seconds=self._mid_sec,
            high_seconds=self._high_sec,
            started_at=now,
            eta_low=now + timedelta(seconds=self._low_sec),
            eta_mid=now + timedelta(seconds=self._mid_sec),
            eta_high=now + timedelta(seconds=self._high_sec),
        )

    def update(self, pos_seconds: float, segment_count: int) -> ProgressSnapshot:
        now = self._now_fn()
        elapsed = max(0.0, float(self._monotonic_fn()) - self._start_mono)
        clamped_pos = max(0.0, min(pos_seconds, self.duration_seconds)) if self.duration_seconds > 0 else max(0.0, pos_seconds)
        pct = (
            min(100.0, (clamped_pos / self.duration_seconds) * 100.0)
            if self.duration_seconds > 0
            else 0.0
        )

        # Blend prior estimate with observed RTF during early warmup (< 8% progress)
        if clamped_pos >= 5.0 and elapsed >= 1.0:
            observed_rtf = elapsed / clamped_pos
            weight = min(1.0, pct / 8.0) if pct > 0 else 0.5
            effective_rtf = (weight * observed_rtf) + ((1.0 - weight) * self._prior_rtf)
        else:
            effective_rtf = self._prior_rtf

        remaining_audio = max(0.0, self.duration_seconds - clamped_pos)
        remaining_sec = remaining_audio * effective_rtf
        eta = now + timedelta(seconds=remaining_sec)

        return ProgressSnapshot(
            pos_seconds=clamped_pos,
            duration_seconds=self.duration_seconds,
            percent=pct,
            segment_count=segment_count,
            elapsed_seconds=elapsed,
            remaining_seconds=remaining_sec,
            eta=eta,
            effective_rtf=effective_rtf,
            resources=self.monitor.sample(),
        )
