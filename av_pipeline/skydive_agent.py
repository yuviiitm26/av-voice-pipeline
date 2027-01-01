from __future__ import annotations
import os
import re
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image


_SKYDIVE_SYSTEM_PROMPT = """You are Skydive, a real-time desktop computer-use agent.
You observe the user's live desktop screenshot and execute their goal step-by-step until it is complete.

You MUST respond ONLY with a single valid JSON object (no markdown fences, no extra text):
{
  "status": "continue" | "done",
  "action": "click" | "double_click" | "right_click" | "type_text" | "press_hotkey" | "scroll" | "annotate_only" | "wait" | "done",
  "target_element": "<short label of UI element>",
  "x": <integer pixel x center on the image, 0 if not applicable>,
  "y": <integer pixel y center on the image, 0 if not applicable>,
  "box": [<x1>, <y1>, <x2>, <y2>],
  "text_to_type": "<text to type if action is type_text, else empty>",
  "press_enter": <true or false, whether to press Enter after typing>,
  "hotkey": ["ctrl", "t"],
  "scroll_delta": <integer e.g. -300 down, 300 up, 0 if not scrolling>,
  "is_destructive": <true if deleting files, closing unsaved work, sending messages/emails, or submitting payments, else false>,
  "thought": "<concise 1-sentence status for the user HUD>"
}

Rules:
1. If the user is asking a "where is..." or "show me..." question (tutor mode), use action="annotate_only" with the target box/x/y and status="done".
2. Use press_hotkey (e.g. ["ctrl", "t"], ["ctrl", "l"], ["alt", "tab"], ["win"]) whenever it is faster and more reliable than clicking.
3. For type_text, if the input field is not focused yet, also provide its x and y coordinates so the client clicks it first, then types.
4. Check the previous steps history carefully: if the goal is already visibly achieved on screen, return action="done" and status="done".
5. Keep thoughts short (under 12 words) so they read cleanly on a floating HUD pill.
"""

_DESTRUCTIVE_KEYWORDS = (
    "delete", "remove permanently", "format", "erase", "uninstall",
    "shutdown", "restart", "send email", "submit payment", "purchase", "buy now",
)


def _extract_json(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _resize_for_qwen_vl(pil_img: Image.Image, max_width: int = 1288) -> Image.Image:
    """Resizes screenshot to multiples of 28 (Qwen2.5-VL / UI-TARS native patch size)."""
    orig_w, orig_h = pil_img.size
    scale = min(1.0, max_width / float(orig_w))
    new_w = max(28, int(round((orig_w * scale) / 28)) * 28)
    new_h = max(28, int(round((orig_h * scale) / 28)) * 28)
    if (new_w, new_h) != (orig_w, orig_h):
        return pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return pil_img


@dataclass
class SkydiveSession:
    """Tracks multi-step goal state and rolling action history for one WebSocket connection."""
    goal: str = ""
    step_count: int = 0
    max_steps: int = 10
    history: List[Dict[str, Any]] = field(default_factory=list)
    active: bool = False
    pending_confirmation: Optional[Dict[str, Any]] = None

    def start(self, goal: str, max_steps: int = 10) -> None:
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


class SkydiveAgent:
    """
    Multi-step visual computer-use agent for Skydive Mode.
    Supports both Qwen/Qwen2.5-VL-7B-Instruct and ByteDance-Seed/UI-TARS-1.5-7B
    (auto bfloat16 on L4/A100, auto 4-bit NF4 on free 16GB T4).
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id or os.environ.get(
            "SKYDIVE_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct"
        )
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model: Any = None
        self.processor: Any = None
        self.loaded: bool = False

    def load_model(self) -> bool:
        if self.device != "cuda":
            print("[SkydiveAgent] No CUDA GPU available.")
            return False

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor  # type: ignore

            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            force_4bit = os.environ.get("VLM_LOAD_4BIT", "0") == "1"
            use_4bit = force_4bit or (total_vram_gb < 20.0)

            print(
                f"[SkydiveAgent] Loading {self.model_id} on GPU "
                f"({total_vram_gb:.1f} GB VRAM, {'4-bit NF4' if use_4bit else 'bfloat16'})..."
            )

            load_kwargs: Dict[str, Any] = {"device_map": "auto"}
            if use_4bit:
                from transformers import BitsAndBytesConfig  # type: ignore
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
            else:
                load_kwargs["torch_dtype"] = torch.bfloat16

            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_id, **load_kwargs
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.loaded = True
            print(f"[SkydiveAgent] {self.model_id} ready.")
            return True
        except Exception as exc:
            print(f"[SkydiveAgent] Failed to load {self.model_id}: {exc}")
            self.loaded = False
            return False

    def plan_next_step(
        self,
        screen_bgr: np.ndarray,
        session: SkydiveSession,
    ) -> Dict[str, Any]:
        """Evaluates the current screenshot + goal + history and returns the next SkydiveStep."""
        if not self.loaded:
            raise RuntimeError("SkydiveAgent model is not loaded.")

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2RGB)
        pil_img = _resize_for_qwen_vl(Image.fromarray(rgb))
        w, h = pil_img.size

        history_str = (
            json.dumps(session.history, ensure_ascii=False)
            if session.history
            else "None (this is step 1)"
        )
        user_prompt = (
            f"Image resolution: {w}x{h} pixels (x in [0, {w}], y in [0, {h}]).\n"
            f"User Goal: \"{session.goal}\"\n"
            f"Step: {session.step_count + 1} of {session.max_steps}\n"
            f"Previous Steps: {history_str}\n"
            "Return ONLY the JSON object for the single next action."
        )

        messages = [
            {"role": "system", "content": _SKYDIVE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]

        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_prompt],
            images=[pil_img],
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=260,
                do_sample=False,
            )

        trimmed_ids = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw_output = self.processor.batch_decode(
            trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        parsed = _extract_json(raw_output)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        action = str(parsed.get("action", "done")).lower().strip()
        status = str(parsed.get("status", "continue")).lower().strip()
        if action == "done":
            status = "done"

        # Normalize center coordinates
        raw_x = float(parsed.get("x", 0) or 0)
        raw_y = float(parsed.get("y", 0) or 0)
        has_coords = raw_x > 0 or raw_y > 0
        norm_x = float(np.clip(raw_x / float(w), 0.0, 1.0)) if has_coords else 0.0
        norm_y = float(np.clip(raw_y / float(h), 0.0, 1.0)) if has_coords else 0.0

        # Normalize bounding box [x1, y1, x2, y2] -> [0..1]
        raw_box = parsed.get("box")
        norm_box: Optional[List[float]] = None
        if isinstance(raw_box, list) and len(raw_box) == 4:
            try:
                bx1, by1, bx2, by2 = [float(v) for v in raw_box]
                if bx2 > bx1 and by2 > by1:
                    norm_box = [
                        float(np.clip(bx1 / float(w), 0.0, 1.0)),
                        float(np.clip(by1 / float(h), 0.0, 1.0)),
                        float(np.clip(bx2 / float(w), 0.0, 1.0)),
                        float(np.clip(by2 / float(h), 0.0, 1.0)),
                    ]
                    if not has_coords:
                        norm_x = (norm_box[0] + norm_box[2]) / 2.0
                        norm_y = (norm_box[1] + norm_box[3]) / 2.0
                        has_coords = True
            except Exception:
                norm_box = None

        if norm_box is None and has_coords:
            # Synthesize a neat highlight box around the click point
            pad_x, pad_y = 0.025, 0.03
            norm_box = [
                max(0.0, norm_x - pad_x),
                max(0.0, norm_y - pad_y),
                min(1.0, norm_x + pad_x),
                min(1.0, norm_y + pad_y),
            ]

        thought = str(parsed.get("thought", "") or "").strip() or f"Executing {action}"
        target_element = str(parsed.get("target_element", "") or "").strip()

        # Jev Safety Gate: check both model flag and safety keywords
        combined_text = f"{session.goal} {thought} {target_element}".lower()
        is_destructive = bool(parsed.get("is_destructive", False)) or any(
            kw in combined_text for kw in _DESTRUCTIVE_KEYWORDS
        )
        if action in ("annotate_only", "wait", "done"):
            is_destructive = False

        hotkey_raw = parsed.get("hotkey", [])
        hotkey = [str(k).lower().strip() for k in hotkey_raw] if isinstance(hotkey_raw, list) else []

        step_payload: Dict[str, Any] = {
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
            "thought": thought,
            "latency_ms": elapsed_ms,
            "step_index": session.step_count + 1,
            "max_steps": session.max_steps,
            "model_id": self.model_id,
        }
        return step_payload
