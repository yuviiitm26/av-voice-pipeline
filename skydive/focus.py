"""
Event-driven Windows foreground window focus waiter.
Prevents focus race conditions (e.g. typing into Chrome while Notepad is still opening)
by polling GetForegroundWindow() until the newly launched window actually takes focus.
"""
from __future__ import annotations
import time
import ctypes
import asyncio
from typing import Callable, Optional


def get_foreground_hwnd() -> int:
    """Returns the native Win32 HWND of the currently focused window (0 on non-Windows)."""
    user32 = getattr(ctypes, "windll", None)
    if user32 is None:
        return 0
    try:
        return int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        return 0


async def wait_for_focus_change(
    prev_hwnd: int,
    timeout_s: float = 2.5,
    poll_s: float = 0.08,
    hwnd_getter: Optional[Callable[[], int]] = None,
) -> bool:
    """
    Waits until the foreground HWND changes away from prev_hwnd (and is non-zero).
    Returns True if a new window gained focus before timeout_s, False on timeout.
    """
    getter = hwnd_getter or get_foreground_hwnd
    deadline = time.monotonic() + timeout_s

    while time.monotonic() < deadline:
        cur = getter()
        if cur != 0 and cur != prev_hwnd:
            # Tiny grace pause so the new window's input message queue is ready
            await asyncio.sleep(0.12)
            return True
        await asyncio.sleep(poll_s)

    return False
