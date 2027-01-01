import asyncio
from skydive.focus import wait_for_focus_change


def test_wait_for_focus_change_detects_new_window():
    seq = iter([100, 100, 205])
    changed = asyncio.run(
        wait_for_focus_change(prev_hwnd=100, timeout_s=1.0, poll_s=0.01, hwnd_getter=lambda: next(seq, 205))
    )
    assert changed is True


def test_wait_for_focus_change_times_out_cleanly():
    changed = asyncio.run(
        wait_for_focus_change(prev_hwnd=100, timeout_s=0.06, poll_s=0.02, hwnd_getter=lambda: 100)
    )
    assert changed is False
