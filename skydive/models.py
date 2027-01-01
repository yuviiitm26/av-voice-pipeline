"""Core Pydantic data contracts for the 4-tier Skydive cascade."""
from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ActionKind(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    TYPE_TEXT = "type_text"
    PRESS_HOTKEY = "press_hotkey"
    SCROLL = "scroll"
    LAUNCH_APP = "launch_app"
    ANNOTATE_ONLY = "annotate_only"
    WAIT = "wait"
    DONE = "done"


class UIElement(BaseModel):
    """An interactive UI control extracted from the Windows UI Automation tree."""
    id: int
    role: str
    name: str
    box: List[float]  # Normalized [x1, y1, x2, y2] in [0.0, 1.0]
    norm_x: float
    norm_y: float

    def to_compact_line(self) -> str:
        clean_name = self.name.replace("\n", " ").strip()[:60]
        px = int(round(self.norm_x * 100))
        py = int(round(self.norm_y * 100))
        return f'[{self.id}] {self.role} "{clean_name}" @({px}%,{py}%)'


class PolicyVerdict(BaseModel):
    """Deterministic safety assessment produced by the Jev Policy Engine."""
    allowed: bool = True
    requires_confirmation: bool = False
    risk_score: float = Field(0.0, ge=0.0, le=1.0)
    reason: str = "Safe action"
    matched_rule: str = "default_allow"


class ActionStep(BaseModel):
    """Single executable step produced by Tier 0, Tier 1 (UIA+LLM), or Tier 2 (Vision)."""
    tier: Literal["tier0_local", "tier1_uia_llm", "tier2_vision"]
    status: Literal["continue", "done", "need_confirmation"] = "continue"
    action: ActionKind = ActionKind.DONE
    target_element: str = ""
    element_id: Optional[int] = None
    norm_x: float = 0.0
    norm_y: float = 0.0
    box: Optional[List[float]] = None
    text_to_type: str = ""
    press_enter: bool = False
    hotkey: List[str] = Field(default_factory=list)
    scroll_delta: int = 0
    app_command: str = ""
    thought: str = ""
    heard_command: str = ""
    model_used: str = "local"
    policy: PolicyVerdict = Field(default_factory=PolicyVerdict)
    latency_ms: float = 0.0
    step_index: int = 1
    max_steps: int = 8


class TelemetryRecord(BaseModel):
    """Per-command performance & cost telemetry for benchmarking."""
    timestamp_iso: str
    command: str
    tier: str
    model_used: str
    asr_ms: float = 0.0
    uia_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    est_cost_usd: float = 0.0
    uia_elements_count: int = 0
    status: str = "ok"
