import sys
import os
# Ensure the root directory is in the path so av_pipeline imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import io
import json
import base64
import asyncio
import tempfile
import subprocess
from typing import Any, Dict, Optional

import cv2
import numpy as np
import soundfile as sf
import librosa
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn

from av_pipeline.audio import StreamingASREngine
from av_pipeline.skydive_agent import SkydiveAgent, SkydiveSession


app = FastAPI(title="Skydive Free Open-Source Server")

_asr: Optional[StreamingASREngine] = None
_agent: Optional[SkydiveAgent] = None


def _decode_image_b64(img_b64: str) -> Optional[np.ndarray]:
    if not img_b64:
        return None
    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]
    raw = base64.b64decode(img_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _decode_audio_b64(audio_b64: str, mime: str = "audio/webm") -> np.ndarray:
    """Decodes browser WebM/WAV audio bytes into 16kHz float32 mono numpy array."""
    if "," in audio_b64:
        audio_b64 = audio_b64.split(",", 1)[1]
    raw = base64.b64decode(audio_b64)

    # Try direct soundfile decode first (WAV/FLAC/OGG)
    try:
        audio_f32, sr_in = sf.read(io.BytesIO(raw), dtype="float32")
    except Exception:
        # Fallback: convert WebM/Opus via ffmpeg (installed on Colab/Linux)
        suffix = ".webm" if "webm" in mime else ".audio"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
            tmp_in.write(raw)
            in_path = tmp_in.name
        out_path = in_path + ".wav"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", in_path, "-ar", "16000", "-ac", "1", out_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            audio_f32, sr_in = sf.read(out_path, dtype="float32")
        finally:
            for p in (in_path, out_path):
                if os.path.exists(p):
                    os.remove(p)

    if audio_f32.ndim > 1:
        audio_f32 = audio_f32.mean(axis=1)
    if sr_in != 16000:
        audio_f32 = librosa.resample(audio_f32, orig_sr=sr_in, target_sr=16000)
    return audio_f32.astype(np.float32)


@app.on_event("startup")
def load_models() -> None:
    global _asr, _agent
    print("[Skydive Server] Loading ASR + Multi-Step VLM...")
    _asr = StreamingASREngine(device="cuda")
    _asr.load_model()

    _agent = SkydiveAgent(device="cuda")
    _agent.load_model()
    print(f"[Skydive Server] Ready! ASR={_asr.backend} | VLM={_agent.model_id} (loaded={_agent.loaded})")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "asr": _asr.backend if _asr else "unloaded",
        "vlm": _agent.model_id if _agent else "unloaded",
        "vlm_loaded": _agent.loaded if _agent else False,
    }


@app.websocket("/ws/skydive")
async def skydive_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    session = SkydiveSession()
    print("[Skydive WS] Client connected.")

    await websocket.send_json({
        "type": "ready",
        "asr": _asr.backend if _asr else "none",
        "vlm": _agent.model_id if _agent else "none",
    })

    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type", "")

            if msg_type == "interrupt":
                session.stop()
                await websocket.send_json({
                    "type": "interrupted",
                    "message": "Stopped by user.",
                })
                continue

            if msg_type == "confirm_response":
                approved = bool(msg.get("approved", False))
                pending = session.pending_confirmation
                session.pending_confirmation = None
                if approved and pending and session.active:
                    pending["status"] = "continue"
                    session.record(pending)
                    await websocket.send_json({"type": "step", "step": pending})
                else:
                    session.stop()
                    await websocket.send_json({
                        "type": "done",
                        "message": "Action cancelled by user.",
                    })
                continue

            if msg_type == "start_goal":
                goal_text = str(msg.get("text", "") or "").strip()
                asr_ms = 0.0

                # Transcribe audio if provided instead of raw text
                if not goal_text and msg.get("audio_b64"):
                    await websocket.send_json({"type": "status", "message": "Transcribing voice..."})
                    audio_f32 = await asyncio.to_thread(
                        _decode_audio_b64,
                        msg["audio_b64"],
                        msg.get("audio_mime", "audio/webm"),
                    )
                    asr_res = await asyncio.to_thread(_asr.transcribe, audio_f32)  # type: ignore
                    goal_text = asr_res["text"].strip()
                    asr_ms = round(asr_res["total_duration_ms"], 1)

                if not goal_text:
                    await websocket.send_json({"type": "error", "message": "Could not hear a command."})
                    continue

                # Voice barge-in stop command
                if goal_text.lower().strip(".!? ") in ("stop", "cancel", "abort", "halt"):
                    session.stop()
                    await websocket.send_json({
                        "type": "interrupted",
                        "message": f"Stopped on voice command: '{goal_text}'",
                    })
                    continue

                max_steps = int(msg.get("max_steps", 8))
                session.start(goal_text, max_steps=max_steps)
                await websocket.send_json({
                    "type": "transcript",
                    "text": goal_text,
                    "asr_ms": asr_ms,
                })

                # Evaluate initial frame immediately
                screen_img = _decode_image_b64(msg.get("image_b64", ""))
                if screen_img is None:
                    await websocket.send_json({"type": "error", "message": "Missing screenshot."})
                    session.stop()
                    continue

                await _run_single_step(websocket, session, screen_img)
                continue

            if msg_type == "frame":
                if not session.active:
                    continue
                if session.step_count >= session.max_steps:
                    session.stop()
                    await websocket.send_json({
                        "type": "done",
                        "message": f"Reached max steps ({session.max_steps}).",
                    })
                    continue

                screen_img = _decode_image_b64(msg.get("image_b64", ""))
                if screen_img is None:
                    continue
                await _run_single_step(websocket, session, screen_img)
                continue

    except WebSocketDisconnect:
        print("[Skydive WS] Client disconnected.")
    except Exception as exc:
        print(f"[Skydive WS] Error: {exc}")
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass


async def _run_single_step(
    websocket: WebSocket,
    session: SkydiveSession,
    screen_img: np.ndarray,
) -> None:
    if _agent is None or not _agent.loaded:
        await websocket.send_json({
            "type": "error",
            "message": "VLM agent is not loaded on GPU.",
        })
        session.stop()
        return

    await websocket.send_json({
        "type": "status",
        "message": f"Thinking (step {session.step_count + 1}/{session.max_steps})...",
    })

    step = await asyncio.to_thread(_agent.plan_next_step, screen_img, session)

    if step["status"] == "need_confirmation":
        session.pending_confirmation = step
        await websocket.send_json({"type": "confirm_required", "step": step})
        return

    if step["action"] == "done" or step["status"] == "done":
        if step["action"] == "annotate_only":
            # Send annotation highlight first, then mark done
            await websocket.send_json({"type": "step", "step": step})
        session.stop()
        await websocket.send_json({
            "type": "done",
            "message": step.get("thought", "Goal complete!"),
            "step": step,
        })
        return

    session.record(step)
    await websocket.send_json({"type": "step", "step": step})


if __name__ == "__main__":
    port = int(os.environ.get("SKYDIVE_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
