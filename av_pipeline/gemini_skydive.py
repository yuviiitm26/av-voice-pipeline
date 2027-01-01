"""
Direct Gemini 2.5 Flash + Jev Safety Brain engine for Skydive Mode.
- Accepts RAW audio (no Whisper/ASR needed!) + JPEG desktop screenshot in a single Gemini 2.5 Flash call.
- Uses Gemini 2.5's native [ymin, xmin, ymax, xmax] (0-1000) box_2d localization for pinpoint UI clicking.
- Passes every proposed step through the Jev Decision Brain (JevBrainRouter) for risk scoring & safety gating.
"""
from __future__ import annotations
import os
import json
import time
import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

try:
    from .brain import JevBrainRouter
except Exception:
    JevBrainRouter = None  # type: ignore


def load_local_env() -> None:
    """Loads key=value pairs from the project's .env file into os.environ (without overwriting)."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and not os.environ.get(k):
                os.environ[k] = v
    except Exception:
        pass


_GEMINI_SKYDIVE_SYSTEM = """You are Skydive, a real-time desktop computer-use agent running on Windows.
You receive a desktop screenshot (and on step 1, either a raw voice audio clip or a text goal) and must execute the user's goal step-by-step until complete.

Return ONLY a valid JSON object matching this exact schema:
{
  "heard_command": "<exact transcription of what the user said in the audio, or the user goal text>",
  "status": "continue" | "done",
  "action": "click" | "double_click" | "right_click" | "type_text" | "press_hotkey" | "scroll" | "annotate_only" | "wait" | "done",
  "target_element": "<short name of the UI element>",
  "box_2d": [ymin, xmin, ymax, xmax],
  "text_to_type": "<text to type if action is type_text, else empty string>",
  "press_enter": true or false,
  "hotkey": ["ctrl", "t"],
  "scroll_delta": 0,
  "confidence": 0.95,
  "is_destructive": false,
  "thought": "<short status under 12 words for the floating HUD>"
}

Coordinate & Behavior Rules:
1. box_2d MUST be [ymin, xmin, ymax, xmax] on a 0 to 1000 normalized scale (0,0 = top-left; 1000,1000 = bottom-right). Set box_2d to [0, 0, 0, 0] if no element coordinate is needed.
2. If the user asks a "where is..." or "show me..." question, use action="annotate_only" with box_2d on the element and status="done".
3. Prefer press_hotkey (e.g. ["ctrl", "t"], ["ctrl", "l"], ["win"], ["alt", "tab"]) whenever faster and cleaner than clicking.
4. For type_text, include box_2d of the input field if it needs to be clicked to focus first.
5. If the user says "stop", "cancel", or "abort" in audio, set action="done", status="done", thought="Stopped by voice".
6. Check Previous Steps carefully: if the goal is already visibly achieved on screen, return action="done" and status="done".
7. Set is_destructive=true for deleting files, closing windows with unsaved work, sending messages/emails, or submitting payments.
"""

_DESTRUCTIVE_KEYWORDS = (
    "delete", "remove permanently", "format", "erase", "uninstall",
    "shutdown", "restart", "send email", "submit payment", "purchase", "buy now",
)


@dataclass
class GeminiSkydiveSession:
    goal: str = ""
    step_count: int = 0
    max_steps: int = 8
    history: List[Dict[str, Any]] = field(default_factory=list)
    active: bool = False
    pending_confirmation: Optional[Dict[str, Any]] = None

    def start(self, goal: str = "", max_steps: int = 8) -> None:
        self.goal = goal.strip()
        self.step_count = 0
        self.max_steps = max_steps
        self.history.clear()
        self.active = True
        self.pending_confirmation = None

    def stop(self) -> None:
        self.active = False
        self.pending_confirmation = None

    def record(self, step: Dict[str, Any]) -> None:
        self.step_count += 1
        self.history.append({
            "step": self.step_count,
            "action": step.get("action"),
            "target": step.get("target_element"),
            "thought": step.get("thought"),
        })
        if len(self.history) > 6:
            self.history = self.history[-6:]


class GeminiJevSkydiveAgent:
    """
    Hybrid Gemini 2.5 Flash (Native Audio + Vision Grounding) + JevBrainRouter (Risk & Safety Gate).
    Runs directly from your Windows laptop with zero local GPU required.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> None:
        load_local_env()
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError("Missing GEMINI_API_KEY. Paste your free Google AI Studio key.")
        self.model_id = model_id or os.environ.get("GEMINI_SKYDIVE_MODEL", "gemini-3.5-flash-lite")
        self.client = genai.Client(api_key=self.api_key)
        self.jev = JevBrainRouter() if JevBrainRouter is not None else None

    def _decode_b64(self, data_b64: str) -> bytes:
        if "," in data_b64:
            data_b64 = data_b64.split(",", 1)[1]
        return base64.b64decode(data_b64)

    def plan_next_step(
        self,
        image_b64: str,
        session: GeminiSkydiveSession,
        audio_b64: Optional[str] = None,
        audio_mime: str = "audio/webm",
    ) -> Dict[str, Any]:
        """
        Single-pass multimodal call to Gemini 2.5 Flash (native audio + screenshot),
        followed by JevBrainRouter safety/risk evaluation.
        """
        t0 = time.perf_counter()
        img_bytes = self._decode_b64(image_b64)

        parts: List[Any] = [
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
        ]

        if audio_b64:
            clean_mime = audio_mime.split(";")[0].strip() or "audio/webm"
            audio_bytes = self._decode_b64(audio_b64)
            parts.append(types.Part.from_bytes(data=audio_bytes, mime_type=clean_mime))

        history_str = (
            json.dumps(session.history, ensure_ascii=False)
            if session.history
            else "None (this is step 1)"
        )
        goal_line = (
            f"User Goal: \"{session.goal}\""
            if session.goal
            else "User Goal: Listen to the attached voice audio clip and transcribe it into heard_command."
        )
        prompt_text = (
            f"{goal_line}\n"
            f"Step: {session.step_count + 1} of {session.max_steps}\n"
            f"Previous Steps: {history_str}\n"
            "Return ONLY the JSON action object."
        )
        parts.append(prompt_text)

        response = self.client.models.generate_content(
            model=self.model_id,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=_GEMINI_SKYDIVE_SYSTEM,
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=320,
            ),
        )

        parsed = json.loads(response.text)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        heard_command = str(parsed.get("heard_command", "") or "").strip()
        if not session.goal and heard_command:
            session.goal = heard_command

        action = str(parsed.get("action", "done")).lower().strip()
        status = str(parsed.get("status", "continue")).lower().strip()
        if action == "done":
            status = "done"

        # Convert Gemini native box_2d [ymin, xmin, ymax, xmax] (0-1000) -> [x1, y1, x2, y2] (0.0-1.0)
        box_2d = parsed.get("box_2d")
        norm_box: Optional[List[float]] = None
        norm_x, norm_y = 0.0, 0.0
        if isinstance(box_2d, list) and len(box_2d) == 4:
            try:
                ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
                if xmax > xmin and ymax > ymin:
                    x1 = max(0.0, min(1.0, xmin / 1000.0))
                    y1 = max(0.0, min(1.0, ymin / 1000.0))
                    x2 = max(0.0, min(1.0, xmax / 1000.0))
                    y2 = max(0.0, min(1.0, ymax / 1000.0))
                    norm_box = [x1, y1, x2, y2]
                    norm_x = (x1 + x2) / 2.0
                    norm_y = (y1 + y2) / 2.0
            except Exception:
                norm_box = None

        thought = str(parsed.get("thought", "") or "").strip() or f"Executing {action}"
        target_element = str(parsed.get("target_element", "") or "").strip()

        # ── Jev Decision Brain + Risk Gate ──
        jev_summary = ""
        jev_destructive = False
        jev_risk = 0.1
        if self.jev is not None and (session.goal or thought):
            jev_dec = self.jev.evaluate(f"{session.goal} {thought}")
            jev_destructive = bool(jev_dec.is_destructive)
            jev_risk = float(jev_dec.risk_score)
            jev_summary = f"Jev[{jev_dec.action.value}, risk={jev_risk:.2f}]"

        combined = f"{session.goal} {thought} {target_element}".lower()
        is_destructive = (
            bool(parsed.get("is_destructive", False))
            or jev_destructive
            or any(kw in combined for kw in _DESTRUCTIVE_KEYWORDS)
        )
        if action in ("annotate_only", "wait", "done"):
            is_destructive = False

        hotkey_raw = parsed.get("hotkey", [])
        hotkey = [str(k).lower().strip() for k in hotkey_raw] if isinstance(hotkey_raw, list) else []

        return {
            "heard_command": heard_command or session.goal,
            "status": "need_confirmation" if is_destructive else status,
            "action": action,
            "target_element": target_element,
            "norm_x": norm_x,
            "norm_y": norm_y,
            "box": norm_box,
            "text_to_type": str(parsed.get("text_to_type", "") or ""),
            "press_enter": bool(parsed.get("press_enter", False)),
            "hotkey": hotkey,
            "scroll_delta": int(parsed.get("scroll_delta", 0) or 0),
            "is_destructive": is_destructive,
            "jev_summary": jev_summary,
            "jev_risk": jev_risk,
            "thought": thought,
            "latency_ms": elapsed_ms,
            "step_index": session.step_count + 1,
            "max_steps": session.max_steps,
            "model_id": f"{self.model_id} + Jev",
        }
