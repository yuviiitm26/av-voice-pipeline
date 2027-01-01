"""
Skydive — Single Clean Entrypoint (`python app.py`).
Launches:
  1. Transparent click-through Windows HUD overlay (skydive/overlay.py)
  2. Local WebSocket + Web UI controller (http://127.0.0.1:7862, web/index.html)
  3. 4-Tier Cascade Agent (Tier 0 Local -> Tier 1 UIA+LLM -> Tier 2 Vision -> Jev Policy)
  4. Global Esc kill-switch
"""
from __future__ import annotations
import json
import ctypes
import asyncio
import threading
import webbrowser
from pathlib import Path
from typing import Dict, Optional


def enable_dpi_awareness() -> None:
    """
    Declares Per-Monitor DPI awareness BEFORE tkinter/mss/pyautogui initialize so all
    Windows subsystems share the exact same 1:1 physical pixel coordinate space on
    125%/150% scaled laptops.
    """
    if not hasattr(ctypes, "windll"):
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


enable_dpi_awareness()

from aiohttp import web

from skydive.agent import CascadeSession, CascadeSkydiveAgent
from skydive.actuator import execute_step
from skydive.focus import get_foreground_hwnd, wait_for_focus_change
from skydive.models import ActionKind
from skydive.overlay import SkydiveOverlay


LOCAL_PORT = 7862
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"


class SkydiveApp:
    def __init__(self, overlay: SkydiveOverlay) -> None:
        self.overlay = overlay
        self.agent = CascadeSkydiveAgent()
        self.session = CascadeSession()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.local_ws: Optional[web.WebSocketResponse] = None
        self._goal_task: Optional[asyncio.Task] = None
        self._confirm_event: Optional[asyncio.Event] = None
        self._confirm_approved: bool = False
        self.voice_enabled: bool = True
        self.require_wake_word: bool = False

    def schedule_interrupt(self) -> None:
        if self.loop:
            asyncio.run_coroutine_threadsafe(self._interrupt(), self.loop)

    def schedule_confirm(self, approved: bool) -> None:
        if self.loop:
            asyncio.run_coroutine_threadsafe(self._confirm(approved), self.loop)

    def schedule_toggle_voice(self, enabled: bool) -> None:
        self.voice_enabled = enabled
        if self.loop:
            asyncio.run_coroutine_threadsafe(
                self._send_ui({"type": "set_voice_enabled", "enabled": enabled}), self.loop
            )

    async def _send_ui(self, payload: dict) -> None:
        if self.local_ws and not self.local_ws.closed:
            await self.local_ws.send_json(payload)

    async def _log(self, msg: str) -> None:
        print(f"[Skydive] {msg}")
        await self._send_ui({"log": msg})

    async def _speak(self, text: str) -> None:
        if self.voice_enabled and text:
            await self._send_ui({"type": "speak", "text": text})

    async def _interrupt(self) -> None:
        self.session.stop()
        await self._send_ui({"type": "stop_speech"})
        if self._confirm_event:
            self._confirm_approved = False
            self._confirm_event.set()
        if self._goal_task and not self._goal_task.done():
            self._goal_task.cancel()
        self.overlay.clear_highlight()
        self.overlay.add_step("Stopped by user.", state="error", auto_hide_ms=3500)
        self.overlay.set_status("Skydive: Stopped", "#EF4444")
        await self._log("Interrupted.")

    async def _confirm(self, approved: bool) -> None:
        self._confirm_approved = approved
        if self._confirm_event:
            self._confirm_event.set()

    async def _run_goal(
        self,
        text_goal: str = "",
        audio_b64: Optional[str] = None,
        audio_mime: str = "audio/webm",
    ) -> None:
        asr_ms = 0.0
        first_audio = audio_b64 if (not text_goal and audio_b64) else None
        try:
            self.session.start(text_goal, max_steps=8)
            self.overlay.set_goal(text_goal if text_goal else "Listening & planning...")

            while self.session.active and self.session.step_count < self.session.max_steps:
                step_num = self.session.step_count + 1
                self.overlay.set_status(f"Thinking (step {step_num}/{self.session.max_steps})...", "#38BDF8")

                step, rec, state_hash = await self.agent.plan_next_step(
                    self.session,
                    asr_ms=asr_ms if step_num == 1 else 0.0,
                    audio_b64=first_audio,
                    audio_mime=audio_mime,
                    require_wake_word=self.require_wake_word,
                )
                if rec.status.startswith("dropped:"):
                    await self._log(f"[Voice Gate] {step.thought}")
                    self.overlay.set_status("Skydive: Ready", "#10B981")
                    self.session.stop()
                    return
                if first_audio:
                    first_audio = None
                    if self.session.goal:
                        self.overlay.set_goal(self.session.goal)
                        await self._log(f"Heard: \"{self.session.goal}\"")
                if not self.session.active:
                    return

                await self._send_ui({
                    "type": "metric",
                    "tier": rec.tier,
                    "total_ms": rec.total_ms,
                })

                tier_badge = {"tier0_local": "T0", "tier1_uia_llm": "T1-UIA", "tier2_vision": "T2-VIS"}.get(step.tier, step.tier)

                # Deterministic Jev Safety Gate
                if step.status == "need_confirmation":
                    self.overlay.ask_confirmation(step.thought, box=step.box)
                    await self._speak(f"Please confirm: {step.thought}")
                    await self._log(f"[JEV POLICY] {step.policy.reason} (risk={step.policy.risk_score:.2f})")
                    self._confirm_event = asyncio.Event()
                    self._confirm_approved = False
                    await self._confirm_event.wait()
                    self._confirm_event = None
                    if not self._confirm_approved or not self.session.active:
                        self.session.stop()
                        self.overlay.add_step("Cancelled by user.", state="warn", auto_hide_ms=4000)
                        self.overlay.set_status("Skydive: Cancelled", "#F59E0B")
                        await self._speak("Cancelled.")
                        return

                # Execute action (even when status=="done" for single-step Tier 0 / annotate_only)
                prev_hwnd = get_foreground_hwnd()
                if step.action != ActionKind.DONE:
                    self.session.record(step, state_hash=state_hash)
                    self.overlay.set_status(f"[{tier_badge}] {step.thought}", "#22D3EE")
                    self.overlay.add_step(
                        f"[{tier_badge} {step.latency_ms:.0f}ms] {step.thought}",
                        state="done" if step.status == "done" else "active",
                        auto_hide_ms=5500 if step.status == "done" else 0,
                    )
                    await self._speak(step.thought)
                    res = await asyncio.to_thread(execute_step, step, self.overlay)
                    await self._log(
                        f"Step {step_num} [{tier_badge} | {step.model_used} | {step.latency_ms:.0f}ms "
                        f"| UIA={rec.uia_ms:.0f}ms ({rec.uia_elements_count} els) | Jev={step.policy.risk_score:.2f}]: "
                        f"{res} — {step.thought}"
                    )

                if step.status == "done" or step.action == ActionKind.DONE:
                    if step.action == ActionKind.DONE:
                        self.overlay.add_step(f"Done: {step.thought}", state="done", auto_hide_ms=5500)
                        await self._speak(step.thought or "Done.")
                    self.session.stop()
                    self.overlay.set_status(f"Done ({tier_badge}, {step.latency_ms:.0f}ms)", "#10B981")
                    return

                # Event-driven focus waiter for app launches / window switches; short settle for clicks
                hk_set = tuple(step.hotkey)
                if step.action == ActionKind.LAUNCH_APP or hk_set in (("alt", "tab"), ("win", "d")):
                    await wait_for_focus_change(prev_hwnd, timeout_s=2.5)
                else:
                    await asyncio.sleep(0.35)

            if self.session.active:
                self.session.stop()
                self.overlay.set_status("Skydive: Reached max steps", "#F59E0B")

        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.session.stop()
            self.overlay.add_step(f"Error: {str(exc)[:65]}", state="error", auto_hide_ms=6000)
            self.overlay.set_status("Skydive: Error", "#EF4444")
            await self._log(f"ERROR: {exc}")

    async def _esc_watcher(self) -> None:
        if not hasattr(ctypes, "windll"):
            return
        while True:
            if self.session.active:
                if ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000:
                    await self._interrupt()
                    await asyncio.sleep(0.4)
            await asyncio.sleep(0.06)

    async def _handle_index(self, _req: web.Request) -> web.Response:
        return web.Response(text=WEB_INDEX.read_text(encoding="utf-8"), content_type="text/html")

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=20 * 1024 * 1024)
        await ws.prepare(request)
        self.local_ws = ws

        summary = self.agent.providers.summary()
        await self._send_ui({"type": "provider_info", "summary": summary})
        self.overlay.set_status("Skydive: 4-Tier Cascade Ready", "#10B981")

        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            d = json.loads(msg.data)
            dtype = d.get("type", "")

            if dtype == "interrupt":
                await self._interrupt()
            elif dtype == "set_wake_word":
                self.require_wake_word = bool(d.get("enabled", False))
                await self._log(f"Wake-Word Guard: {'ON' if self.require_wake_word else 'OFF'}")
            elif dtype == "interim_transcript":
                preview = str(d.get("text", "") or "").strip()
                if preview and not self.session.active:
                    self.overlay.set_status(f"Hearing: \"{preview[:52]}\"", "#38BDF8")
            elif dtype in ("text_goal", "audio_goal"):
                if self._goal_task and not self._goal_task.done():
                    self._goal_task.cancel()
                self._goal_task = asyncio.create_task(
                    self._run_goal(
                        text_goal=d.get("text", "") if dtype == "text_goal" else "",
                        audio_b64=d.get("audio_b64") if dtype == "audio_goal" else None,
                        audio_mime=d.get("audio_mime", "audio/webm"),
                    )
                )
        return ws

    def start_background(self) -> None:
        def _run() -> None:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self._serve())

        threading.Thread(target=_run, daemon=True).start()

    async def _serve(self) -> None:
        app = web.Application()
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/local_ws", self._handle_ws)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", LOCAL_PORT).start()
        asyncio.create_task(self._esc_watcher())
        print(f"[Skydive] Active providers: {self.agent.providers.summary()}")
        print(f"[Skydive] Controller live at http://127.0.0.1:{LOCAL_PORT}")
        webbrowser.open(f"http://127.0.0.1:{LOCAL_PORT}")
        await asyncio.Future()


def main() -> None:
    app_ref: Dict[str, SkydiveApp] = {}
    overlay = SkydiveOverlay(
        on_stop=lambda: app_ref["a"].schedule_interrupt() if "a" in app_ref else None,
        on_confirm=lambda ok: app_ref["a"].schedule_confirm(ok) if "a" in app_ref else None,
        on_toggle_voice=lambda en: app_ref["a"].schedule_toggle_voice(en) if "a" in app_ref else None,
    )
    app = SkydiveApp(overlay)
    app_ref["a"] = app
    app.start_background()
    overlay.run()


if __name__ == "__main__":
    main()
