"""Fast screen capture with optional Set-of-Mark (SoM) overlay for Tier 2 Vision fallback."""
from __future__ import annotations
import io
import base64
from typing import List, Optional, Tuple
from PIL import Image, ImageDraw

from .models import UIElement


def get_screen_size() -> Tuple[int, int]:
    try:
        import mss  # type: ignore
        with mss.mss() as sct:
            mon = sct.monitors[1]
            return int(mon["width"]), int(mon["height"])
    except Exception:
        import pyautogui
        sz = pyautogui.size()
        return int(sz[0]), int(sz[1])


def apply_som_overlay(
    pil_img: Image.Image,
    elements: Optional[List[UIElement]] = None,
) -> Image.Image:
    """
    Draws a lightweight Set-of-Mark (SoM) coordinate grid + numbered UIA tags on a COPY
    of the screenshot sent to Tier 2 Vision. Never shown on the user's real screen.
    Significantly improves click accuracy for small open-source VLMs.
    """
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    # Subtle 0-1000 reference ticks along top and left edges every 100 units
    for tick in range(100, 1000, 100):
        tx = int(w * (tick / 1000.0))
        ty = int(h * (tick / 1000.0))
        draw.line([(tx, 0), (tx, 8)], fill=(56, 189, 248), width=1)
        draw.text((tx + 2, 2), str(tick), fill=(56, 189, 248))
        draw.line([(0, ty), (8, ty)], fill=(56, 189, 248), width=1)
        draw.text((2, ty + 2), str(tick), fill=(56, 189, 248))

    # Draw numbered badges on top known UIA elements so VLM has spatial anchors
    if elements:
        for el in elements[:25]:
            x1 = int(el.box[0] * w)
            y1 = int(el.box[1] * h)
            x2 = int(el.box[2] * w)
            y2 = int(el.box[3] * h)
            draw.rectangle([x1, y1, x2, y2], outline=(34, 211, 238), width=1)
            tag = str(el.id)
            draw.rectangle([x1, max(0, y1 - 12), x1 + len(tag) * 7 + 6, y1], fill=(15, 23, 42))
            draw.text((x1 + 3, max(0, y1 - 11)), tag, fill=(255, 255, 255))

    return img


def capture_screen_b64(
    max_width: int = 1280,
    quality: int = 75,
    elements: Optional[List[UIElement]] = None,
    draw_som: bool = True,
) -> str:
    """Captures primary monitor via mss (~15 ms), optionally adds SoM overlay, returns JPEG base64."""
    try:
        import mss  # type: ignore
        with mss.mss() as sct:
            mon = sct.monitors[1]
            raw = sct.grab(mon)
            pil_img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    except Exception:
        from PIL import ImageGrab
        pil_img = ImageGrab.grab()

    if pil_img.width > max_width:
        ratio = max_width / float(pil_img.width)
        pil_img = pil_img.resize(
            (max_width, int(pil_img.height * ratio)), Image.Resampling.LANCZOS
        )

    if draw_som:
        pil_img = apply_som_overlay(pil_img, elements=elements)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
