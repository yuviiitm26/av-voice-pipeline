from __future__ import annotations
import os
import re
import json
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from .core import ActionType, TargetType, JevDecision


_SYSTEM_PROMPT = """You are a precise desktop UI automation agent.
Given a desktop screenshot and a user's spoken command, decide the single best UI action to take and locate the exact target element (icon, button, input box, tab, link, etc.).

Respond ONLY with a valid JSON object (no markdown fences, no extra text) using this exact schema:
{
  "action": "Click_Element" | "Type_Text" | "Scroll" | "Launch_App" | "Close_App" | "No_Action",
  "target": "Browser" | "Editor" | "Terminal" | "General_UI",
  "target_element": "short name of the UI element to interact with",
  "x": <integer pixel x coordinate on the image, or 0 if not applicable>,
  "y": <integer pixel y coordinate on the image, or 0 if not applicable>,
  "text_to_type": "<text to type if action is Type_Text, else empty string>",
  "scroll_delta": <integer scroll amount, e.g. -240 for down or 240 for up, 0 if not scrolling>,
  "confidence": <float between 0.0 and 1.0>,
  "is_destructive": <true or false>,
  "reasoning": "<one short sentence explaining the action>"
}
"""


def _extract_json(raw: str) -> Dict[str, Any]:
    """Extracts the first JSON object from VLM output."""
    text = raw.strip()
    # Strip markdown code fences if present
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
    """
    Resizes screenshot to multiples of 28 (Qwen2.5-VL's native patch size)
    so the model sees the exact pixel dimensions without internal rescaling.
    """
    orig_w, orig_h = pil_img.size
    scale = min(1.0, max_width / float(orig_w))
    new_w = max(28, int(round((orig_w * scale) / 28)) * 28)
    new_h = max(28, int(round((orig_h * scale) / 28)) * 28)
    if (new_w, new_h) != (orig_w, orig_h):
        return pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return pil_img


class QwenVLMController:
    """
    Unified Vision-Language Brain + Grounder powered by Qwen2.5-VL-7B-Instruct.
    Designed for Colab Pro GPUs (L4 24GB / A100 40-80GB in bfloat16, or T4 16GB in 4-bit).
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id or os.environ.get("VLM_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model: Any = None
        self.processor: Any = None
        self.loaded: bool = False

    def load_model(self) -> bool:
        if self.device != "cuda":
            print("[VLM] No CUDA GPU detected; skipping Qwen2.5-VL load.")
            return False

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor  # type: ignore

            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            force_4bit = os.environ.get("VLM_LOAD_4BIT", "0") == "1"
            use_4bit = force_4bit or (total_vram_gb < 20.0)

            print(
                f"[VLM] Loading {self.model_id} on GPU ({total_vram_gb:.1f} GB VRAM, "
                f"{'4-bit' if use_4bit else 'bfloat16'})..."
            )

            load_kwargs: Dict[str, Any] = {
                "device_map": "auto",
            }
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
                self.model_id,
                **load_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.loaded = True
            print(f"[VLM] {self.model_id} loaded successfully.")
            return True
        except Exception as exc:
            print(f"[VLM] Could not load {self.model_id}: {exc}")
            self.loaded = False
            return False

    def evaluate_and_ground(
        self,
        screen_bgr: np.ndarray,
        transcript: str,
    ) -> Tuple[JevDecision, Dict[str, Any], str, int]:
        """
        Runs Qwen2.5-VL on the screenshot + voice transcript and returns:
        (JevDecision, grounding_dict, text_to_type, scroll_delta)
        """
        if not self.loaded:
            raise RuntimeError("QwenVLMController is not loaded.")

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2RGB)
        pil_img = _resize_for_qwen_vl(Image.fromarray(rgb))
        w, h = pil_img.size

        user_prompt = (
            f"Image resolution: {w}x{h} pixels (x in [0, {w}], y in [0, {h}]).\n"
            f"User voice command: \"{transcript}\"\n"
            "Return ONLY the JSON action object."
        )

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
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
                max_new_tokens=220,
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
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Parse enums safely
        try:
            action = ActionType(parsed.get("action", "No_Action"))
        except ValueError:
            action = ActionType.NO_ACTION

        try:
            target = TargetType(parsed.get("target", "General_UI"))
        except ValueError:
            target = TargetType.GENERAL_UI

        conf = float(np.clip(float(parsed.get("confidence", 0.85)), 0.0, 1.0))
        is_dest = bool(parsed.get("is_destructive", action == ActionType.CLOSE_APP))
        risk = 0.85 if is_dest else (0.15 if action in (ActionType.CLICK_ELEMENT, ActionType.LAUNCH_APP, ActionType.SCROLL) else 0.30)

        auto_exec = (conf >= 0.70) and (not is_dest)
        req_conf = is_dest or (0.40 <= conf < 0.70)

        reasoning = str(parsed.get("reasoning", "")).strip() or f"VLM selected {action.value}"
        reasoning = f"[{elapsed_ms:.0f}ms] {reasoning}"

        decision = JevDecision(
            action=action,
            action_confidence=conf,
            target=target,
            target_confidence=conf,
            is_destructive=is_dest,
            risk_score=risk,
            reasoning=reasoning,
            raw_logits={action.value: conf},
            requires_confirmation=req_conf,
            auto_execute=auto_exec,
        )

        # Normalize coordinates to [0.0, 1.0]
        raw_x = float(parsed.get("x", 0) or 0)
        raw_y = float(parsed.get("y", 0) or 0)
        found = (raw_x > 0 or raw_y > 0) and action != ActionType.NO_ACTION
        norm_x = float(np.clip(raw_x / float(w), 0.0, 1.0)) if found else 0.0
        norm_y = float(np.clip(raw_y / float(h), 0.0, 1.0)) if found else 0.0

        grounding = {
            "target": str(parsed.get("target_element", transcript)),
            "found": found,
            "norm_x": norm_x,
            "norm_y": norm_y,
            "confidence": conf if found else 0.0,
            "method": f"vlm:{self.model_id}",
            "all_candidates": [],
        }

        text_to_type = str(parsed.get("text_to_type", "") or "")
        scroll_delta = int(parsed.get("scroll_delta", -240) or -240)
        return decision, grounding, text_to_type, scroll_delta
