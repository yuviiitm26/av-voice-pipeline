"""
Deterministic Jev Safety & Risk Policy Engine (v2 — Prompt-Injection Hardened).
Auditable local policy layer that gates:
  1. Destructive phrases (delete, format, payments, shutdown, send email)
  2. High-risk hotkeys (Alt+F4, Shift+Delete, Win+R)
  3. Goal-bound shell/app allowlist (blocks unrequested PowerShell/CMD/Run launches
     to defend against prompt injection hidden inside untrusted webpage UIA labels)
"""
from __future__ import annotations
from typing import Tuple

from .models import ActionKind, ActionStep, PolicyVerdict


_DESTRUCTIVE_PHRASES: Tuple[str, ...] = (
    "delete", "remove permanently", "empty recycle", "format", "erase",
    "uninstall", "shutdown", "restart", "reboot", "sign out", "log out",
    "send email", "send message", "submit payment", "purchase", "buy now",
    "transfer money", "wipe", "drop table",
)

_HIGH_RISK_HOTKEYS = {
    ("alt", "f4"),
    ("shift", "delete"),
    ("ctrl", "shift", "delete"),
    ("win", "r"),
}

_PRIVILEGED_SHELL_TOKENS: Tuple[str, ...] = (
    "powershell", "cmd.exe", "wt.exe", "regedit", "taskmgr", "command prompt", "terminal",
)


class JevPolicyEngine:
    """Auditable local safety policy engine for desktop automation."""

    def __init__(self, confirm_threshold: float = 0.65) -> None:
        self.confirm_threshold = confirm_threshold

    def evaluate(self, step: ActionStep, goal: str = "") -> PolicyVerdict:
        goal_lower = (goal or "").lower()

        # Read-only / passive actions are always safe
        if step.action in (ActionKind.ANNOTATE_ONLY, ActionKind.WAIT, ActionKind.DONE, ActionKind.SCROLL):
            return PolicyVerdict(
                allowed=True,
                requires_confirmation=False,
                risk_score=0.05,
                reason="Non-destructive observation/navigation action.",
                matched_rule="passive_safe",
            )

        # 1. Prompt-Injection Defense: block unrequested privileged shells / Run dialog
        step_action_blob = " ".join([
            step.app_command or "",
            step.text_to_type or "",
            step.target_element or "",
            step.thought or "",
        ]).lower()

        for tok in _PRIVILEGED_SHELL_TOKENS:
            if tok in step_action_blob and tok not in goal_lower and "shell" not in goal_lower:
                return PolicyVerdict(
                    allowed=False,
                    requires_confirmation=True,
                    risk_score=0.95,
                    reason=f"Goal-binding violation: '{tok}' was not requested in user goal (possible prompt injection).",
                    matched_rule=f"goal_bound_shell:{tok}",
                )

        # 2. High-risk hotkeys (e.g. Alt+F4, Shift+Delete, Win+R)
        hk = tuple(k.lower().strip() for k in step.hotkey)
        if step.action == ActionKind.PRESS_HOTKEY and hk in _HIGH_RISK_HOTKEYS:
            return PolicyVerdict(
                allowed=True,
                requires_confirmation=True,
                risk_score=0.85,
                reason=f"High-risk hotkey ({'+'.join(hk)}) requires user approval.",
                matched_rule="high_risk_hotkey",
            )

        # 3. Destructive phrases across goal, thought, target, and typed text
        combined = f"{goal_lower} {step_action_blob}"
        for phrase in _DESTRUCTIVE_PHRASES:
            if phrase in combined:
                return PolicyVerdict(
                    allowed=True,
                    requires_confirmation=True,
                    risk_score=0.90,
                    reason=f"Matched destructive policy rule: '{phrase}'.",
                    matched_rule=f"destructive:{phrase}",
                )

        # 4. Normal interactive actions
        risk = 0.25 if step.action in (ActionKind.TYPE_TEXT, ActionKind.CLICK, ActionKind.DOUBLE_CLICK) else 0.15
        return PolicyVerdict(
            allowed=True,
            requires_confirmation=risk >= self.confirm_threshold,
            risk_score=risk,
            reason="Standard desktop interaction within policy.",
            matched_rule="standard_interaction",
        )
