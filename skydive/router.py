"""
Tier 0: Deterministic Local Fast-Path Router (<1 ms, $0, zero network).
Handles common single-intent OS, browser, and media commands immediately without
burning LLM tokens or network round-trips.
"""
from __future__ import annotations
import re
import time
from typing import Optional

from .models import ActionKind, ActionStep


# Exact/regex rules for unambiguous single-step commands (only fires when the command
# is simple—multi-step goals like "open a new tab and search YouTube" fall through to Tier 1!)
_MULTI_STEP_CONJUNCTIONS = re.compile(
    r"\b(and then|then|and search|and type|and play|and open|and click|and go to|for )\b",
    re.IGNORECASE,
)

_APP_LAUNCH_MAP = {
    "notepad": ("notepad.exe", "Opening Notepad"),
    "calculator": ("calc.exe", "Opening Calculator"),
    "calc": ("calc.exe", "Opening Calculator"),
    "terminal": ("wt.exe", "Opening Windows Terminal"),
    "powershell": ("powershell.exe", "Opening PowerShell"),
    "command prompt": ("cmd.exe", "Opening Command Prompt"),
    "file explorer": ("explorer.exe", "Opening File Explorer"),
    "explorer": ("explorer.exe", "Opening File Explorer"),
    "task manager": ("taskmgr.exe", "Opening Task Manager"),
    "settings": ("ms-settings:", "Opening Windows Settings"),
    "youtube": ("https://www.youtube.com", "Opening YouTube"),
    "google": ("https://www.google.com", "Opening Google"),
    "github": ("https://github.com", "Opening GitHub"),
    "gmail": ("https://mail.google.com", "Opening Gmail"),
}


class Tier0Router:
    """Fast deterministic router for simple, unambiguous OS/browser actions."""

    def route(self, command: str) -> Optional[ActionStep]:
        t0 = time.perf_counter()
        raw = command.strip()
        if not raw:
            return None

        text = re.sub(r"[^\w\s]", "", raw.lower()).strip()

        # Never intercept multi-step compound instructions; let Tier 1 UIA+LLM plan them
        if _MULTI_STEP_CONJUNCTIONS.search(raw):
            return None

        step = self._match_rule(text, raw)
        if step is not None:
            step.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            step.heard_command = raw
        return step

    def _match_rule(self, text: str, raw: str) -> Optional[ActionStep]:
        # 1. Stop / Cancel
        if text in ("stop", "cancel", "abort", "halt", "stop it", "stop now"):
            return ActionStep(
                tier="tier0_local",
                status="done",
                action=ActionKind.DONE,
                thought="Stopped immediately.",
                model_used="tier0-deterministic",
            )

        # 2. Scrolling
        if text in ("scroll down", "go down", "page down"):
            return ActionStep(
                tier="tier0_local",
                status="done",
                action=ActionKind.SCROLL,
                scroll_delta=-420,
                thought="Scrolling down.",
                model_used="tier0-deterministic",
            )
        if text in ("scroll up", "go up", "page up"):
            return ActionStep(
                tier="tier0_local",
                status="done",
                action=ActionKind.SCROLL,
                scroll_delta=420,
                thought="Scrolling up.",
                model_used="tier0-deterministic",
            )

        # 3. Browser / Window Hotkeys
        hotkey_rules = {
            ("new tab", "open new tab", "open a new tab"): (["ctrl", "t"], "Opening a new tab."),
            ("close tab", "close this tab"): (["ctrl", "w"], "Closing current tab."),
            ("reopen tab", "reopen closed tab", "undo close tab"): (["ctrl", "shift", "t"], "Reopening last closed tab."),
            ("refresh", "reload", "reload page", "refresh page"): (["ctrl", "r"], "Refreshing page."),
            ("go back", "back", "previous page"): (["alt", "left"], "Navigating back."),
            ("go forward", "forward", "next page"): (["alt", "right"], "Navigating forward."),
            ("switch window", "next window", "alt tab"): (["alt", "tab"], "Switching window."),
            ("minimize all", "show desktop", "go to desktop"): (["win", "d"], "Showing desktop."),
            ("copy", "copy this", "copy that"): (["ctrl", "c"], "Copied selection."),
            ("paste", "paste here", "paste it"): (["ctrl", "v"], "Pasted clipboard."),
            ("undo", "undo that"): (["ctrl", "z"], "Undid last action."),
            ("select all",): (["ctrl", "a"], "Selected all."),
            ("close window", "close this window", "close app"): (["alt", "f4"], "Closing active window."),
            ("volume up", "louder", "increase volume"): (["volumeup"], "Increasing volume."),
            ("volume down", "quieter", "decrease volume"): (["volumedown"], "Decreasing volume."),
            ("mute", "mute volume", "unmute"): (["volumemute"], "Toggling mute."),
            ("play pause", "pause music", "play music", "pause video", "resume video"): (["playpause"], "Toggling media playback."),
            ("screenshot", "take screenshot"): (["win", "shift", "s"], "Opening Snipping Tool."),
        }
        for phrases, (keys, thought) in hotkey_rules.items():
            if text in phrases:
                return ActionStep(
                    tier="tier0_local",
                    status="done",
                    action=ActionKind.PRESS_HOTKEY,
                    hotkey=keys,
                    target_element="+".join(keys),
                    thought=thought,
                    model_used="tier0-deterministic",
                )

        # 4. Direct App / Site Launches (also handles bare site/app names like "youtube" or "notepad")
        if text in _APP_LAUNCH_MAP:
            cmd, thought = _APP_LAUNCH_MAP[text]
            return ActionStep(
                tier="tier0_local",
                status="done",
                action=ActionKind.LAUNCH_APP,
                app_command=cmd,
                target_element=text,
                thought=thought,
                model_used="tier0-deterministic",
            )

        m = re.match(r"^(?:(?:can you|could you|please)\s+)?(?:open|launch|start|go to)\s+(.+)$", text)
        if m:
            app_name = m.group(1).strip()
            if app_name in _APP_LAUNCH_MAP:
                cmd, thought = _APP_LAUNCH_MAP[app_name]
                return ActionStep(
                    tier="tier0_local",
                    status="done",
                    action=ActionKind.LAUNCH_APP,
                    app_command=cmd,
                    target_element=app_name,
                    thought=thought,
                    model_used="tier0-deterministic",
                )

        return None
