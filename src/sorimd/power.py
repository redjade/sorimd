"""OS sleep prevention during active recording and long STT jobs.

Uses Windows `kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`
to prevent automatic idle sleep while keeping display dimming allowed.
Note: `SetThreadExecutionState` is per-thread on Windows, so `acquire()` and
`release()` (or the `prevent_system_sleep()` context manager) must be paired
on the same thread. On non-Windows platforms this is a safe no-op.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import platform
import threading
from typing import Iterator

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def _set_windows_execution_state(flags: int) -> bool:
    if platform.system() != "Windows":
        return False
    try:
        res = ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))
        return bool(res)
    except Exception:
        return False


class ThreadSleepGuard:
    """Per-thread reference-counted guard that prevents automatic Windows idle sleep."""

    def __init__(self, *, keep_display: bool = False) -> None:
        self._keep_display = keep_display
        self._count = 0
        self._owner_thread_id: int | None = None

    @property
    def is_active(self) -> bool:
        return self._count > 0

    def acquire(self) -> bool:
        tid = threading.get_ident()
        if self._count == 0:
            self._owner_thread_id = tid
            flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
            if self._keep_display:
                flags |= ES_DISPLAY_REQUIRED
            _set_windows_execution_state(flags)
        self._count += 1
        return True

    def release(self) -> None:
        if self._count <= 0:
            return
        self._count -= 1
        if self._count == 0:
            # Clear only if still on the owning thread (per-thread Win32 API contract)
            if self._owner_thread_id == threading.get_ident():
                _set_windows_execution_state(ES_CONTINUOUS)
            self._owner_thread_id = None


@contextmanager
def prevent_system_sleep(*, enabled: bool = True, keep_display: bool = False) -> Iterator[bool]:
    """Context manager preventing automatic OS idle sleep on the current thread."""
    if not enabled:
        yield False
        return

    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    if keep_display:
        flags |= ES_DISPLAY_REQUIRED
    active = _set_windows_execution_state(flags)
    try:
        yield active
    finally:
        if active:
            _set_windows_execution_state(ES_CONTINUOUS)
