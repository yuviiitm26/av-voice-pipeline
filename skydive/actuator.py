"""OS-level desktop actuator (PyAutoGUI + native app launcher + HUD highlights)."""
from __future__ import annotations
import os
import time
import subprocess
from typing import Any

from .models import ActionKind, ActionStep


def execute_step(step: ActionStep, overlay: Any) -> str:
    """Flashes the target highlight on the transparent HUD and executes the OS action."""
    import pyautogui
    pyautogui.FAILSAFE = False

    action = step.action
    target = step.target_element or action.value
    sw, sh = pyautogui.size()
    abs_x = int(step.norm_x * sw)
    abs_y = int(step.norm_y * sh)

    if action == ActionKind.ANNOTATE_ONLY:
        overlay.show_highlight(step.box, label=target, color="#A855F7", duration_ms=5000)
        return f"Highlighted '{target}'"

    if step.box:
        color = "#10B981" if step.tier == "tier1_uia_llm" else "#22D3EE"
        overlay.show_highlight(step.box, label=target, color=color, duration_ms=850)
        time.sleep(0.18)

    if action == ActionKind.LAUNCH_APP and step.app_command:
        if step.app_command.startswith(("http://", "https://")) or step.app_command.endswith(":"):
            os.startfile(step.app_command)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(step.app_command, shell=True)
        return f"Launched {step.app_command}"

    if action == ActionKind.CLICK:
        if step.norm_x > 0 or step.norm_y > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.10)
            pyautogui.click()
            return f"Clicked '{target}' ({abs_x}, {abs_y})"
        return "Click skipped (no coordinates)"

    if action == ActionKind.DOUBLE_CLICK:
        if step.norm_x > 0 or step.norm_y > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.10)
            pyautogui.doubleClick()
            return f"Double-clicked '{target}' ({abs_x}, {abs_y})"
        return "Double-click skipped"

    if action == ActionKind.RIGHT_CLICK:
        if step.norm_x > 0 or step.norm_y > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.10)
            pyautogui.rightClick()
            return f"Right-clicked '{target}' ({abs_x}, {abs_y})"
        return "Right-click skipped"

    if action == ActionKind.TYPE_TEXT:
        if step.norm_x > 0 or step.norm_y > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.10)
            pyautogui.click()
            time.sleep(0.08)
        if step.text_to_type:
            # Clear existing URL/text in address bars so we don't append onto an existing URL
            target_l = target.lower()
            if any(k in target_l for k in ("address", "url", "search")) or step.text_to_type.startswith(("http://", "https://")):
                pyautogui.hotkey("ctrl", "a")
                time.sleep(0.05)
                pyautogui.press("backspace")
            pyautogui.write(step.text_to_type, interval=0.02)
        if step.press_enter:
            pyautogui.press("enter")
        return f"Typed '{step.text_to_type}'"

    if action == ActionKind.PRESS_HOTKEY and step.hotkey:
        pyautogui.hotkey(*step.hotkey)
        return f"Pressed {'+'.join(step.hotkey)}"

    if action == ActionKind.SCROLL:
        delta = step.scroll_delta or -350
        if step.norm_x > 0 or step.norm_y > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.08)
        pyautogui.scroll(delta)
        return f"Scrolled {delta}"

    if action == ActionKind.WAIT:
        time.sleep(0.6)
        return "Waited for UI"

    return f"Done ({action.value})"
