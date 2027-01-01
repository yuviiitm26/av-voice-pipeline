"""
Windows Skydive Thin Client.
Supports TWO backends from one sleek local controller (http://127.0.0.1:7862):
  1. Direct Gemini 2.5 Flash + Jev Brain (DEFAULT — zero Colab, zero tunnel, native voice + screen!)
  2. Colab / Kaggle WebSocket Server (optional open-source GPU backend)

Features:
  - Transparent click-through Windows HUD overlay (clients/overlay.py)
  - Hands-Free Auto-VAD browser mic + Manual Record + Text Goal
  - Fast mss screen capture + PyAutoGUI multi-step actuator
  - Global Esc kill-switch + Jev destructive-action confirmation
"""
from __future__ import annotations
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import io
import json
import time
import base64
import ctypes
import asyncio
import threading
import webbrowser
from typing import Any, Dict, Optional

from PIL import Image
from aiohttp import web
import websockets

from clients.overlay import SkydiveOverlay
from av_pipeline.gemini_skydive import GeminiJevSkydiveAgent, GeminiSkydiveSession, load_local_env


LOCAL_UI_PORT = 7862


def capture_screen_b64(quality: int = 75) -> str:
    """Fast screenshot capture using mss (fallback to PIL.ImageGrab), JPEG compressed."""
    try:
        import mss  # type: ignore
        with mss.mss() as sct:
            monitor = sct.monitors[1]  # primary display
            raw = sct.grab(monitor)
            pil_img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    except Exception:
        from PIL import ImageGrab
        pil_img = ImageGrab.grab()

    # Downscale slightly if > 1440px wide for ultra-fast API upload & token efficiency
    if pil_img.width > 1440:
        ratio = 1440.0 / pil_img.width
        pil_img = pil_img.resize(
            (1440, int(pil_img.height * ratio)), Image.Resampling.LANCZOS
        )

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def execute_skydive_step(step: Dict[str, Any], overlay: SkydiveOverlay) -> str:
    """Highlights the target on the transparent HUD and executes the desktop action."""
    import pyautogui
    pyautogui.FAILSAFE = False

    action = str(step.get("action", "done")).lower()
    target = step.get("target_element", "") or action
    box = step.get("box")
    nx = float(step.get("norm_x", 0.0) or 0.0)
    ny = float(step.get("norm_y", 0.0) or 0.0)

    sw, sh = pyautogui.size()
    abs_x = int(nx * sw)
    abs_y = int(ny * sh)

    if action == "annotate_only":
        overlay.show_highlight(box, label=target, color="#A855F7", duration_ms=5000)
        return f"Highlighted '{target}' on screen"

    if box:
        overlay.show_highlight(box, label=target, color="#22D3EE", duration_ms=900)
        time.sleep(0.20)  # Brief visual flash so user sees where Skydive is about to act

    if action == "click":
        if nx > 0 or ny > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.12)
            pyautogui.click()
            return f"Clicked {target} ({abs_x}, {abs_y})"
        return "Click skipped (no coordinates)"

    if action == "double_click":
        if nx > 0 or ny > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.12)
            pyautogui.doubleClick()
            return f"Double-clicked {target} ({abs_x}, {abs_y})"
        return "Double-click skipped (no coordinates)"

    if action == "right_click":
        if nx > 0 or ny > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.12)
            pyautogui.rightClick()
            return f"Right-clicked {target} ({abs_x}, {abs_y})"
        return "Right-click skipped (no coordinates)"

    if action == "type_text":
        text = str(step.get("text_to_type", "") or "")
        if nx > 0 or ny > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.12)
            pyautogui.click()
            time.sleep(0.1)
        if text:
            pyautogui.write(text, interval=0.025)
        if step.get("press_enter"):
            pyautogui.press("enter")
        return f"Typed '{text}'"

    if action == "press_hotkey":
        keys = step.get("hotkey") or []
        if keys:
            pyautogui.hotkey(*keys)
            return f"Pressed hotkey {'+'.join(keys)}"
        return "Hotkey skipped (empty)"

    if action == "scroll":
        delta = int(step.get("scroll_delta", -300) or -300)
        if nx > 0 or ny > 0:
            pyautogui.moveTo(abs_x, abs_y, duration=0.1)
        pyautogui.scroll(delta)
        return f"Scrolled {delta}"

    if action == "wait":
        time.sleep(0.8)
        return "Waited for UI to settle"

    return f"No-op ({action})"


_MIC_BRIDGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Skydive — Gemini 3.5 Flash Lite + Jev</title>
<style>
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0B1120; color: #F8FAFC; margin: 0; padding: 24px; }
  .card { max-width: 700px; margin: 0 auto; background: #111827; border: 1px solid #1F2937; border-radius: 14px; padding: 22px; box-shadow: 0 12px 30px rgba(0,0,0,0.4); }
  h1 { margin: 0 0 6px; font-size: 22px; color: #38BDF8; }
  p.sub { margin: 0 0 16px; color: #94A3B8; font-size: 13px; }
  label { display: block; font-size: 12px; color: #94A3B8; margin-bottom: 6px; }
  input[type=text], input[type=password] { width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 8px; border: 1px solid #334155; background: #0F172A; color: #F8FAFC; font-size: 14px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
  .tab { padding: 8px 14px; border-radius: 8px; background: #1E293B; color: #94A3B8; cursor: pointer; font-size: 13px; font-weight: 600; border: 1px solid transparent; }
  .tab.active { background: #0C4A6E; color: #E0F2FE; border-color: #38BDF8; }
  .row { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
  button { padding: 10px 16px; border: none; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 14px; }
  .primary { background: #0284C7; color: white; }
  .primary:hover { background: #0369A1; }
  .green { background: #10B981; color: white; }
  .green.active { background: #059669; box-shadow: 0 0 0 3px rgba(16,185,129,0.35); }
  .red { background: #EF4444; color: white; }
  .pill { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; background: #1E293B; color: #38BDF8; margin-bottom: 12px; }
  #log { margin-top: 16px; background: #020617; border: 1px solid #1E293B; border-radius: 8px; padding: 12px; height: 190px; overflow-y: auto; font-family: Consolas, monospace; font-size: 12px; color: #CBD5E1; white-space: pre-wrap; }
</style>
</head>
<body>
<div class="card">
  <h1>Skydive — Gemini 3.5 Flash Lite + Jev</h1>
  <p class="sub">Real-time voice + screen desktop agent with transparent HUD highlights &amp; Jev safety gating. Press <b>Esc</b> anywhere to stop immediately.</p>
  <div id="connBadge" class="pill">Not Connected</div>

  <div class="tabs">
    <div id="tabGemini" class="tab active" onclick="switchTab('gemini')">Gemini 3.5 Flash Lite + Jev (Direct — No Colab)</div>
    <div id="tabColab" class="tab" onclick="switchTab('colab')">Colab / Kaggle WebSocket</div>
  </div>

  <div id="panelGemini">
    <label>Google AI Studio API Key (Free at aistudio.google.com/apikey)</label>
    <div class="row" style="margin-top:0">
      <input id="geminiKey" type="password" placeholder="AIzaSy... (or leave blank if GEMINI_API_KEY env var is set)" style="flex:1" />
      <button class="primary" onclick="connectGemini()">Activate Gemini + Jev</button>
    </div>
  </div>

  <div id="panelColab" style="display:none">
    <label>Colab / Kaggle WebSocket URL (wss://xxxx.trycloudflare.com/ws/skydive)</label>
    <div class="row" style="margin-top:0">
      <input id="wsUrl" type="text" placeholder="wss://xxxx.trycloudflare.com/ws/skydive" style="flex:1" />
      <button class="primary" onclick="connectCloud()">Connect Colab</button>
    </div>
  </div>

  <div class="row">
    <button id="vadBtn" class="green" onclick="toggleHandsFree()">Start Hands-Free Mic</button>
    <button id="pttBtn" class="primary" onclick="toggleManualRec()">Record Command</button>
    <button id="ttsBtn" class="primary" onclick="toggleSpeech()">Voice Reply: ON</button>
    <button class="red" onclick="sendStop()">STOP (Esc)</button>
  </div>

  <div class="row">
    <input id="textCmd" type="text" placeholder="Or type a multi-step goal (e.g. Open a new tab and search YouTube for lofi music)" style="flex:1" onkeydown="if(event.key==='Enter') sendText()" />
    <button class="primary" onclick="sendText()">Run Goal</button>
  </div>

  <div id="log"></div>
</div>

<script>
const logEl = document.getElementById('log');
const badge = document.getElementById('connBadge');
const localWs = new WebSocket(`ws://${location.host}/local_ws`);

function switchTab(mode) {
  document.getElementById('panelGemini').style.display = mode === 'gemini' ? 'block' : 'none';
  document.getElementById('panelColab').style.display = mode === 'colab' ? 'block' : 'none';
  document.getElementById('tabGemini').classList.toggle('active', mode === 'gemini');
  document.getElementById('tabColab').classList.toggle('active', mode === 'colab');
}

function addLog(msg) {
  const ts = new Date().toLocaleTimeString();
  logEl.textContent += `[${ts}] ${msg}\n`;
  logEl.scrollTop = logEl.scrollHeight;
}

let speechEnabled = true;
let aiSpeaking = false;
let preferredVoice = null;

function pickBestVoice() {
  const voices = window.speechSynthesis ? window.speechSynthesis.getVoices() : [];
  if (!voices.length) return;
  preferredVoice =
    voices.find(v => /aria|jenny|natural|google us english/i.test(v.name) && v.lang.startsWith('en')) ||
    voices.find(v => v.lang.startsWith('en')) ||
    voices[0];
}
if (window.speechSynthesis) {
  pickBestVoice();
  window.speechSynthesis.onvoiceschanged = pickBestVoice;
}

function speakText(text) {
  if (!speechEnabled || !window.speechSynthesis || !text) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    if (preferredVoice) utter.voice = preferredVoice;
    utter.rate = 1.08;
    utter.pitch = 1.0;
    utter.onstart = () => { aiSpeaking = true; };
    utter.onend = () => { setTimeout(() => { aiSpeaking = false; }, 350); };
    utter.onerror = () => { aiSpeaking = false; };
    window.speechSynthesis.speak(utter);
  } catch (e) {
    aiSpeaking = false;
  }
}

function toggleSpeech() {
  speechEnabled = !speechEnabled;
  const btn = document.getElementById('ttsBtn');
  btn.textContent = speechEnabled ? 'Voice Reply: ON' : 'Voice Reply: OFF';
  if (!speechEnabled && window.speechSynthesis) window.speechSynthesis.cancel();
}

localWs.onopen = () => addLog("Connected to local Windows Skydive bridge.");
localWs.onmessage = (ev) => {
  const data = JSON.parse(ev.data);
  if (data.type === 'cloud_status') {
    badge.textContent = data.text;
    badge.style.color = data.connected ? '#34D399' : '#F87171';
  }
  if (data.type === 'speak') {
    speakText(data.text);
  }
  if (data.type === 'stop_speech') {
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    aiSpeaking = false;
  }
  if (data.type === 'set_voice_enabled') {
    speechEnabled = !!data.enabled;
    document.getElementById('ttsBtn').textContent = speechEnabled ? 'Voice Reply: ON' : 'Voice Reply: OFF';
    if (!speechEnabled && window.speechSynthesis) window.speechSynthesis.cancel();
  }
  if (data.log) addLog(data.log);
};

function connectGemini() {
  const api_key = document.getElementById('geminiKey').value.trim();
  localWs.send(JSON.stringify({ type: 'connect_gemini', api_key }));
}

function connectCloud() {
  const url = document.getElementById('wsUrl').value.trim();
  if (!url) return alert("Paste your wss://xxxx.trycloudflare.com/ws/skydive URL first!");
  localWs.send(JSON.stringify({ type: 'connect', url }));
}

function sendText() {
  const el = document.getElementById('textCmd');
  const text = el.value.trim();
  if (!text) return;
  localWs.send(JSON.stringify({ type: 'text_goal', text }));
  addLog(`Sent goal: "${text}"`);
  el.value = '';
}

function sendStop() {
  localWs.send(JSON.stringify({ type: 'interrupt' }));
  addLog("Sent STOP interrupt.");
}

async function sendAudioBlob(blob) {
  const reader = new FileReader();
  reader.onloadend = () => {
    localWs.send(JSON.stringify({
      type: 'audio_goal',
      audio_b64: reader.result,
      audio_mime: blob.type || 'audio/webm'
    }));
    addLog(`Sent voice clip (${Math.round(blob.size / 1024)} KB)`);
  };
  reader.readAsDataURL(blob);
}

// ── Manual Record Button ──
let manualRec = null;
let manualChunks = [];
async function toggleManualRec() {
  const btn = document.getElementById('pttBtn');
  if (manualRec && manualRec.state === 'recording') {
    manualRec.stop();
    btn.textContent = 'Record Command';
    return;
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  manualChunks = [];
  manualRec = new MediaRecorder(stream);
  manualRec.ondataavailable = (e) => { if (e.data.size > 0) manualChunks.push(e.data); };
  manualRec.onstop = () => {
    stream.getTracks().forEach(t => t.stop());
    const blob = new Blob(manualChunks, { type: manualRec.mimeType || 'audio/webm' });
    sendAudioBlob(blob);
  };
  manualRec.start();
  btn.textContent = 'Stop & Send';
  addLog("Recording voice command...");
}

// ── Hands-Free Energy VAD Mode ──
let vadRunning = false;
let vadStream = null;
let vadCtx = null;
let vadRec = null;
let vadChunks = [];
let speaking = false;
let silenceStart = 0;

async function toggleHandsFree() {
  const btn = document.getElementById('vadBtn');
  if (vadRunning) {
    vadRunning = false;
    if (vadRec && vadRec.state === 'recording') vadRec.stop();
    if (vadStream) vadStream.getTracks().forEach(t => t.stop());
    if (vadCtx) vadCtx.close();
    btn.textContent = 'Start Hands-Free Mic';
    btn.classList.remove('active');
    addLog("Hands-free mic stopped.");
    return;
  }
  vadStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  vadCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = vadCtx.createMediaStreamSource(vadStream);
  const analyser = vadCtx.createAnalyser();
  analyser.fftSize = 1024;
  source.connect(analyser);
  const dataArr = new Uint8Array(analyser.fftSize);

  vadRunning = true;
  btn.textContent = 'Hands-Free Listening (Click to Stop)';
  btn.classList.add('active');
  addLog("Hands-free VAD active — just speak naturally!");

  const THRESHOLD = 0.028;
  const SILENCE_MS = 1100;

  function loop() {
    if (!vadRunning) return;
    // Pause mic detection while Skydive is speaking so it doesn't hear itself
    if (aiSpeaking) {
      requestAnimationFrame(loop);
      return;
    }
    analyser.getByteTimeDomainData(dataArr);
    let sum = 0;
    for (let i = 0; i < dataArr.length; i++) {
      const v = (dataArr[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / dataArr.length);
    const now = performance.now();

    if (rms > THRESHOLD) {
      silenceStart = 0;
      if (!speaking) {
        speaking = true;
        vadChunks = [];
        vadRec = new MediaRecorder(vadStream);
        vadRec.ondataavailable = (e) => { if (e.data.size > 0) vadChunks.push(e.data); };
        vadRec.onstop = () => {
          const blob = new Blob(vadChunks, { type: vadRec.mimeType || 'audio/webm' });
          if (blob.size > 2500) sendAudioBlob(blob);
        };
        vadRec.start();
        addLog("Speech detected...");
      }
    } else if (speaking) {
      if (!silenceStart) silenceStart = now;
      if (now - silenceStart > SILENCE_MS) {
        speaking = false;
        silenceStart = 0;
        if (vadRec && vadRec.state === 'recording') vadRec.stop();
      }
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
}
</script>
</body>
</html>
"""


class SkydiveClientRuntime:
    def __init__(self, overlay: SkydiveOverlay) -> None:
        self.overlay = overlay
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.mode: str = "none"  # "gemini" or "colab"
        self.cloud_ws: Any = None
        self.local_ws: Optional[web.WebSocketResponse] = None
        self._cloud_task: Optional[asyncio.Task] = None
        self._gemini_task: Optional[asyncio.Task] = None
        self._running_goal: bool = False

        # Direct Gemini 3.5 Flash Lite + Jev state
        self.gemini_agent: Optional[GeminiJevSkydiveAgent] = None
        self.gemini_session = GeminiSkydiveSession()
        self._confirm_event: Optional[asyncio.Event] = None
        self._confirm_approved: bool = False
        self.voice_enabled: bool = True

    def schedule_interrupt(self) -> None:
        if self.loop:
            asyncio.run_coroutine_threadsafe(self._send_interrupt(), self.loop)

    def schedule_confirm(self, approved: bool) -> None:
        if self.loop:
            asyncio.run_coroutine_threadsafe(self._send_confirm(approved), self.loop)

    def schedule_toggle_voice(self, enabled: bool) -> None:
        self.voice_enabled = enabled
        if self.loop:
            asyncio.run_coroutine_threadsafe(self._sync_voice_flag(enabled), self.loop)

    async def _sync_voice_flag(self, enabled: bool) -> None:
        if self.local_ws and not self.local_ws.closed:
            await self.local_ws.send_json({"type": "set_voice_enabled", "enabled": enabled})

    async def _speak(self, text: str) -> None:
        if not self.voice_enabled or not text:
            return
        if self.local_ws and not self.local_ws.closed:
            await self.local_ws.send_json({"type": "speak", "text": text})

    async def _stop_speech(self) -> None:
        if self.local_ws and not self.local_ws.closed:
            await self.local_ws.send_json({"type": "stop_speech"})

    async def _log_ui(self, msg: str) -> None:
        print(f"[Skydive] {msg}")
        if self.local_ws and not self.local_ws.closed:
            await self.local_ws.send_json({"log": msg})

    async def _set_cloud_badge(self, text: str, connected: bool) -> None:
        if self.local_ws and not self.local_ws.closed:
            await self.local_ws.send_json({
                "type": "cloud_status", "text": text, "connected": connected
            })

    async def _send_interrupt(self) -> None:
        self._running_goal = False
        self.gemini_session.stop()
        await self._stop_speech()
        if self._confirm_event:
            self._confirm_approved = False
            self._confirm_event.set()
        if self._gemini_task and not self._gemini_task.done():
            self._gemini_task.cancel()
        self.overlay.clear_highlight()
        self.overlay.add_step("Stopped by user.", state="error", auto_hide_ms=4000)
        self.overlay.set_status("Skydive: Interrupted", "#EF4444")
        if self.mode == "colab" and self.cloud_ws:
            try:
                await self.cloud_ws.send(json.dumps({"type": "interrupt"}))
            except Exception:
                pass
        await self._log_ui("Goal interrupted.")

    async def _send_confirm(self, approved: bool) -> None:
        if self.mode == "gemini":
            self._confirm_approved = approved
            if self._confirm_event:
                self._confirm_event.set()
        elif self.mode == "colab" and self.cloud_ws:
            await self.cloud_ws.send(json.dumps({
                "type": "confirm_response", "approved": approved
            }))
        await self._log_ui(f"Confirmation sent: {'APPROVED' if approved else 'CANCELLED'}")

    async def _connect_gemini(self, api_key: str) -> None:
        try:
            agent = await asyncio.to_thread(GeminiJevSkydiveAgent, api_key or None)
            self.gemini_agent = agent
            self.mode = "gemini"
            await self._set_cloud_badge(f"Active: {agent.model_id} + Jev", True)
            self.overlay.set_status(f"Skydive: {agent.model_id} + Jev Ready", "#10B981")
            await self._log_ui(f"Direct Gemini + Jev activated ({agent.model_id}, native audio+vision).")
        except Exception as exc:
            await self._set_cloud_badge("Gemini Key Error", False)
            self.overlay.set_status("Skydive: Invalid Gemini Key", "#EF4444")
            await self._log_ui(f"ERROR activating Gemini: {exc}")

    async def _run_gemini_goal(
        self,
        text_goal: str = "",
        audio_b64: Optional[str] = None,
        audio_mime: str = "audio/webm",
    ) -> None:
        if not self.gemini_agent:
            await self._log_ui("Activate Gemini + Jev first!")
            return

        self._running_goal = True
        self.gemini_session.start(goal=text_goal, max_steps=8)
        if text_goal:
            self.overlay.set_goal(text_goal)
        else:
            self.overlay.set_goal("Listening to voice command...")
        first_audio = audio_b64

        try:
            while self._running_goal and self.gemini_session.step_count < self.gemini_session.max_steps:
                step_num = self.gemini_session.step_count + 1
                self.overlay.set_status(
                    f"Gemini + Jev: Thinking (step {step_num}/{self.gemini_session.max_steps})...",
                    "#38BDF8",
                )
                img_b64 = await asyncio.to_thread(capture_screen_b64)

                step = await asyncio.to_thread(
                    self.gemini_agent.plan_next_step,
                    img_b64,
                    self.gemini_session,
                    first_audio,
                    audio_mime,
                )
                # Only send raw audio on step 1; subsequent steps use transcribed session.goal
                if first_audio:
                    first_audio = None
                    heard = step.get("heard_command", "")
                    if heard:
                        self.overlay.set_goal(heard)
                        await self._log_ui(f"Gemini Heard: \"{heard}\"")
                        if heard.lower().strip(".!? ") in ("stop", "cancel", "abort", "halt"):
                            await self._send_interrupt()
                            return

                if not self._running_goal:
                    return

                jev_tag = f" | {step['jev_summary']}" if step.get("jev_summary") else ""

                # Jev Safety Gate confirmation
                if step.get("status") == "need_confirmation":
                    thought = step.get("thought", "Potentially destructive action")
                    self.overlay.ask_confirmation(thought, box=step.get("box"))
                    await self._speak(f"Please confirm: {thought}")
                    await self._log_ui(f"[JEV SAFETY GATE] Approve? {thought}{jev_tag}")
                    self._confirm_event = asyncio.Event()
                    self._confirm_approved = False
                    await self._confirm_event.wait()
                    self._confirm_event = None
                    if not self._confirm_approved or not self._running_goal:
                        self.gemini_session.stop()
                        self._running_goal = False
                        self.overlay.add_step("Action cancelled.", state="warn", auto_hide_ms=4000)
                        self.overlay.set_status("Skydive: Action Cancelled", "#F59E0B")
                        await self._speak("Action cancelled.")
                        return

                action = step.get("action", "done")
                thought = step.get("thought", "")

                if action == "done" or step.get("status") == "done":
                    if action == "annotate_only":
                        res = await asyncio.to_thread(execute_skydive_step, step, self.overlay)
                        self.overlay.add_step(f"{thought}", state="done", auto_hide_ms=7000)
                        await self._log_ui(f"Step {step_num} ({step['latency_ms']}ms): {res}{jev_tag}")
                    else:
                        self.overlay.add_step(f"Done: {thought}", state="done", auto_hide_ms=6000)
                    self.gemini_session.stop()
                    self._running_goal = False
                    self.overlay.set_status(f"Done: {thought}", "#10B981")
                    await self._speak(thought or "Done.")
                    await self._log_ui(f"Completed ({step['latency_ms']}ms): {thought}{jev_tag}")
                    return

                # Execute normal step
                self.gemini_session.record(step)
                self.overlay.set_status(f"Step {step_num}: {thought}", "#22D3EE")
                self.overlay.add_step(f"Step {step_num}: {thought}", state="active")
                await self._speak(thought)
                res = await asyncio.to_thread(execute_skydive_step, step, self.overlay)
                await self._log_ui(
                    f"Step {step_num} ({step['latency_ms']}ms): {res} — {thought}{jev_tag}"
                )

                # Brief pause for UI to update before next observation
                await asyncio.sleep(0.50)

            if self._running_goal:
                self._running_goal = False
                self.gemini_session.stop()
                self.overlay.set_status("Skydive: Reached max steps", "#F59E0B")
                await self._log_ui("Reached max steps.")

        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._running_goal = False
            self.gemini_session.stop()
            self.overlay.set_status(f"Error: {str(exc)[:60]}", "#EF4444")
            await self._log_ui(f"Gemini Error: {exc}")

    # ── Optional Colab WebSocket backend ──
    async def _connect_cloud(self, url: str) -> None:
        if self._cloud_task and not self._cloud_task.done():
            self._cloud_task.cancel()
        if self.cloud_ws:
            try:
                await self.cloud_ws.close()
            except Exception:
                pass
            self.cloud_ws = None

        clean_url = url.strip()
        if clean_url.startswith("https://"):
            clean_url = "wss://" + clean_url[len("https://"):]
        elif clean_url.startswith("http://"):
            clean_url = "ws://" + clean_url[len("http://"):]
        if not clean_url.endswith("/ws/skydive"):
            clean_url = clean_url.rstrip("/") + "/ws/skydive"

        self.mode = "colab"
        self._cloud_task = asyncio.create_task(self._cloud_receiver(clean_url))

    async def _cloud_receiver(self, ws_url: str) -> None:
        try:
            await self._log_ui(f"Connecting to {ws_url}...")
            self.overlay.set_status("Skydive: Connecting...", "#F59E0B")
            async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
                self.cloud_ws = ws
                await self._set_cloud_badge("Connected to Colab GPU", True)
                self.overlay.set_status("Skydive: Colab Connected & Ready", "#10B981")

                async for raw in ws:
                    msg = json.loads(raw)
                    mtype = msg.get("type", "")

                    if mtype == "ready":
                        await self._log_ui(f"Cloud Ready | ASR={msg.get('asr')} | VLM={msg.get('vlm')}")
                    elif mtype == "transcript":
                        txt = msg.get("text", "")
                        self.overlay.set_status(f"Goal: {txt}", "#38BDF8")
                        await self._log_ui(f"Transcript ({msg.get('asr_ms', 0)}ms): \"{txt}\"")
                    elif mtype == "status":
                        self.overlay.set_status(msg.get("message", "Thinking..."), "#38BDF8")
                    elif mtype == "confirm_required":
                        step = msg.get("step", {})
                        thought = step.get("thought", "Potentially destructive action")
                        self.overlay.ask_confirmation(thought, box=step.get("box"))
                        await self._log_ui(f"[SAFETY GATE] Waiting for approval: {thought}")
                    elif mtype == "step":
                        step = msg.get("step", {})
                        thought = step.get("thought", "")
                        idx = step.get("step_index", "?")
                        self.overlay.set_status(f"Step {idx}: {thought}", "#22D3EE")
                        result_str = await asyncio.to_thread(execute_skydive_step, step, self.overlay)
                        await self._log_ui(
                            f"Step {idx} ({step.get('latency_ms', 0)}ms): {result_str} — {thought}"
                        )
                        if self._running_goal and step.get("status") == "continue" and step.get("action") != "annotate_only":
                            await asyncio.sleep(0.55)
                            if self._running_goal and self.cloud_ws:
                                img_b64 = await asyncio.to_thread(capture_screen_b64)
                                await self.cloud_ws.send(json.dumps({
                                    "type": "frame", "image_b64": img_b64
                                }))
                    elif mtype == "done":
                        self._running_goal = False
                        done_msg = msg.get("message", "Done!")
                        self.overlay.set_status(f"Done: {done_msg}", "#10B981")
                        await self._log_ui(f"Completed: {done_msg}")
                    elif mtype == "interrupted":
                        self._running_goal = False
                        self.overlay.set_status("Skydive: Stopped", "#EF4444")
                        await self._log_ui(msg.get("message", "Interrupted"))
                    elif mtype == "error":
                        self._running_goal = False
                        err = msg.get("message", "Unknown error")
                        self.overlay.set_status(f"Error: {err}", "#EF4444")
                        await self._log_ui(f"ERROR: {err}")

        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._running_goal = False
            self.cloud_ws = None
            await self._set_cloud_badge("Disconnected", False)
            self.overlay.set_status("Skydive: Disconnected", "#EF4444")
            await self._log_ui(f"Connection closed: {exc}")

    async def _esc_watcher(self) -> None:
        """Polls Windows Esc key (VK_ESCAPE = 0x1B) globally for instant kill-switch."""
        user32 = getattr(ctypes, "windll", None)
        if not user32:
            return
        while True:
            if self._running_goal:
                if ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000:
                    await self._send_interrupt()
                    await asyncio.sleep(0.4)
            await asyncio.sleep(0.06)

    async def _handle_index(self, request: web.Request) -> web.Response:
        return web.Response(text=_MIC_BRIDGE_HTML, content_type="text/html")

    async def _handle_local_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=20 * 1024 * 1024)
        await ws.prepare(request)
        self.local_ws = ws

        # Auto-activate Gemini if GEMINI_API_KEY is in .env or Windows environment
        load_local_env()
        if os.environ.get("GEMINI_API_KEY") and self.mode == "none":
            await self._connect_gemini(os.environ["GEMINI_API_KEY"])

        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            dtype = data.get("type", "")

            if dtype == "connect_gemini":
                await self._connect_gemini(data.get("api_key", ""))
            elif dtype == "connect":
                await self._connect_cloud(data.get("url", ""))
            elif dtype == "interrupt":
                await self._send_interrupt()
            elif dtype in ("text_goal", "audio_goal"):
                if self.mode == "gemini" and self.gemini_agent:
                    if self._gemini_task and not self._gemini_task.done():
                        self._gemini_task.cancel()
                    self._gemini_task = asyncio.create_task(
                        self._run_gemini_goal(
                            text_goal=data.get("text", "") if dtype == "text_goal" else "",
                            audio_b64=data.get("audio_b64") if dtype == "audio_goal" else None,
                            audio_mime=data.get("audio_mime", "audio/webm"),
                        )
                    )
                elif self.mode == "colab" and self.cloud_ws:
                    self._running_goal = True
                    img_b64 = await asyncio.to_thread(capture_screen_b64)
                    payload: Dict[str, Any] = {
                        "type": "start_goal",
                        "image_b64": img_b64,
                        "max_steps": 8,
                    }
                    if dtype == "text_goal":
                        payload["text"] = data.get("text", "")
                    else:
                        payload["audio_b64"] = data.get("audio_b64", "")
                        payload["audio_mime"] = data.get("audio_mime", "audio/webm")
                    await self.cloud_ws.send(json.dumps(payload))
                else:
                    await self._log_ui("Activate Gemini + Jev (or connect Colab) first!")

        return ws

    def start_background(self) -> None:
        def _runner() -> None:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self._serve())

        t = threading.Thread(target=_runner, daemon=True)
        t.start()

    async def _serve(self) -> None:
        app = web.Application()
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/local_ws", self._handle_local_ws)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", LOCAL_UI_PORT)
        await site.start()

        asyncio.create_task(self._esc_watcher())
        print(f"[Skydive Client] Local controller running at http://127.0.0.1:{LOCAL_UI_PORT}")
        webbrowser.open(f"http://127.0.0.1:{LOCAL_UI_PORT}")

        await asyncio.Future()


def main() -> None:
    runtime_ref: Dict[str, SkydiveClientRuntime] = {}

    overlay = SkydiveOverlay(
        on_stop=lambda: runtime_ref["rt"].schedule_interrupt() if "rt" in runtime_ref else None,
        on_confirm=lambda ok: runtime_ref["rt"].schedule_confirm(ok) if "rt" in runtime_ref else None,
        on_toggle_voice=lambda en: runtime_ref["rt"].schedule_toggle_voice(en) if "rt" in runtime_ref else None,
    )
    rt = SkydiveClientRuntime(overlay)
    runtime_ref["rt"] = rt
    rt.start_background()
    overlay.run()


if __name__ == "__main__":
    main()
