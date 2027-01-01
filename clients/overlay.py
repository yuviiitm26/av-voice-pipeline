"""
Transparent, click-through Windows overlay HUD for Skydive Mode.
Displays:
  - A compact floating status pill at top-center with Voice toggle + STOP (Esc) button
  - A click-through floating transparent Command & Live Steps panel below the pill
  - Glowing highlight boxes + labels over target UI elements before clicking / in tutor mode
  - Inline Approve / Cancel buttons when the Jev Safety Gate flags a destructive action
"""
from __future__ import annotations
import queue
import tkinter as tk
from typing import Callable, Dict, List, Optional, Tuple


TRANSPARENT_KEY = "#010203"


class SkydiveOverlay:
    def __init__(
        self,
        on_stop: Optional[Callable[[], None]] = None,
        on_confirm: Optional[Callable[[bool], None]] = None,
        on_toggle_voice: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._on_stop = on_stop
        self._on_confirm = on_confirm
        self._on_toggle_voice = on_toggle_voice
        self._queue: "queue.Queue[Tuple[str, dict]]" = queue.Queue()
        self._voice_enabled = True

        self.root = tk.Tk()
        self.root.title("Skydive HUD")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=TRANSPARENT_KEY)

        try:
            # On Windows, pixels matching -transparentcolor are invisible AND click-through
            self.root.attributes("-transparentcolor", TRANSPARENT_KEY)
        except tk.TclError:
            pass

        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()
        self.root.geometry(f"{self.screen_w}x{self.screen_h}+0+0")

        # Full-screen transparent click-through canvas for highlight boxes & floating step feed
        self.canvas = tk.Canvas(
            self.root,
            width=self.screen_w,
            height=self.screen_h,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self._highlight_ids: List[int] = []
        self._clear_job: Optional[str] = None

        # Floating step feed state (drawn on canvas so it stays 100% click-through!)
        self._feed_ids: List[int] = []
        self._feed_clear_job: Optional[str] = None
        self._current_goal: str = ""
        self._steps: List[Dict[str, str]] = []

        # Floating top-center HUD pill (opaque so user can click STOP / Voice / Approve / Cancel)
        self.pill = tk.Frame(self.root, bg="#111827", highlightbackground="#38BDF8", highlightthickness=2)
        self.pill.place(relx=0.5, y=14, anchor="n")

        self.dot = tk.Label(self.pill, text="●", fg="#38BDF8", bg="#111827", font=("Segoe UI", 11, "bold"))
        self.dot.pack(side="left", padx=(10, 4), pady=6)

        self.status_var = tk.StringVar(value="Skydive: Ready (http://127.0.0.1:7862)")
        self.status_lbl = tk.Label(
            self.pill,
            textvariable=self.status_var,
            fg="#F9FAFB",
            bg="#111827",
            font=("Segoe UI", 10, "bold"),
        )
        self.status_lbl.pack(side="left", padx=(2, 10), pady=6)

        # Confirmation buttons (hidden by default)
        self.confirm_frame = tk.Frame(self.pill, bg="#111827")
        self.approve_btn = tk.Button(
            self.confirm_frame,
            text="Approve",
            bg="#10B981",
            fg="#FFFFFF",
            activebackground="#059669",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=2,
            command=lambda: self._handle_confirm(True),
        )
        self.approve_btn.pack(side="left", padx=(0, 4))

        self.cancel_btn = tk.Button(
            self.confirm_frame,
            text="Cancel",
            bg="#6B7280",
            fg="#FFFFFF",
            activebackground="#4B5563",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=2,
            command=lambda: self._handle_confirm(False),
        )
        self.cancel_btn.pack(side="left", padx=(0, 6))

        self.voice_btn = tk.Button(
            self.pill,
            text="Voice: ON",
            bg="#1E293B",
            fg="#38BDF8",
            activebackground="#334155",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=2,
            command=self._handle_toggle_voice,
        )
        self.voice_btn.pack(side="right", padx=(4, 6), pady=5)

        self.stop_btn = tk.Button(
            self.pill,
            text="STOP (Esc)",
            bg="#EF4444",
            fg="#FFFFFF",
            activebackground="#DC2626",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=2,
            command=self._handle_stop,
        )
        self.stop_btn.pack(side="right", padx=(4, 10), pady=5)

        self._poll()

    # ── Thread-safe public API ─────────────────────────────────
    def set_status(self, text: str, color: str = "#38BDF8") -> None:
        self._queue.put(("status", {"text": text, "color": color}))

    def set_goal(self, goal_text: str) -> None:
        self._queue.put(("set_goal", {"goal": goal_text}))

    def add_step(self, text: str, state: str = "active", auto_hide_ms: int = 0) -> None:
        """state: 'active' | 'done' | 'warn' | 'error'"""
        self._queue.put(("add_step", {"text": text, "state": state, "auto_hide_ms": auto_hide_ms}))

    def clear_feed(self) -> None:
        self._queue.put(("clear_feed", {}))

    def show_highlight(
        self,
        box: Optional[List[float]],
        label: str = "",
        color: str = "#22D3EE",
        duration_ms: int = 1200,
    ) -> None:
        self._queue.put((
            "highlight",
            {"box": box, "label": label, "color": color, "duration_ms": duration_ms},
        ))

    def clear_highlight(self) -> None:
        self._queue.put(("clear_highlight", {}))

    def ask_confirmation(self, prompt_text: str, box: Optional[List[float]] = None) -> None:
        self._queue.put(("confirm", {"text": prompt_text, "box": box}))

    def close(self) -> None:
        self._queue.put(("close", {}))

    # ── Main-thread handlers ───────────────────────────────────
    def _handle_stop(self) -> None:
        self.confirm_frame.pack_forget()
        self._clear_highlight_now()
        self.status_var.set("Skydive: Stopped")
        self.dot.config(fg="#EF4444")
        if self._on_stop:
            self._on_stop()

    def _handle_toggle_voice(self) -> None:
        self._voice_enabled = not self._voice_enabled
        self.voice_btn.config(
            text="Voice: ON" if self._voice_enabled else "Voice: OFF",
            fg="#38BDF8" if self._voice_enabled else "#94A3B8",
        )
        if self._on_toggle_voice:
            self._on_toggle_voice(self._voice_enabled)

    def _handle_confirm(self, approved: bool) -> None:
        self.confirm_frame.pack_forget()
        self._clear_highlight_now()
        if self._on_confirm:
            self._on_confirm(approved)

    def _clear_highlight_now(self) -> None:
        if self._clear_job:
            try:
                self.root.after_cancel(self._clear_job)
            except Exception:
                pass
            self._clear_job = None
        for item_id in self._highlight_ids:
            self.canvas.delete(item_id)
        self._highlight_ids.clear()

    def _clear_feed_now(self) -> None:
        if self._feed_clear_job:
            try:
                self.root.after_cancel(self._feed_clear_job)
            except Exception:
                pass
            self._feed_clear_job = None
        for item_id in self._feed_ids:
            self.canvas.delete(item_id)
        self._feed_ids.clear()

    def _render_feed_now(self, auto_hide_ms: int = 0) -> None:
        """Draws a sleek floating transparent command + live step card below the top pill."""
        self._clear_feed_now()
        if not self._current_goal and not self._steps:
            return

        card_w = min(640, int(self.screen_w * 0.48))
        x1 = (self.screen_w - card_w) // 2
        x2 = x1 + card_w
        y1 = 62

        visible_steps = self._steps[-5:]
        line_h = 24
        header_h = 34 if self._current_goal else 10
        card_h = header_h + max(1, len(visible_steps)) * line_h + 16
        y2 = y1 + card_h

        # Translucent-feel dark floating border with transparent interior stripes (click-through friendly!)
        bg = self.canvas.create_rectangle(
            x1, y1, x2, y2, fill="#0F172A", outline="#38BDF8", width=2, stipple="gray75"
        )
        self._feed_ids.append(bg)

        cy = y1 + 18
        if self._current_goal:
            goal_disp = self._current_goal if len(self._current_goal) <= 72 else self._current_goal[:69] + "..."
            hdr = self.canvas.create_text(
                x1 + 14, cy,
                text=f"Command: \"{goal_disp}\"",
                anchor="w",
                fill="#38BDF8",
                font=("Segoe UI", 10, "bold"),
            )
            self._feed_ids.append(hdr)
            div = self.canvas.create_line(x1 + 12, cy + 14, x2 - 12, cy + 14, fill="#1E293B", width=1)
            self._feed_ids.append(div)
            cy += 28

        icon_map = {
            "done": ("✓", "#34D399"),
            "active": ("▶", "#22D3EE"),
            "warn": ("⚠", "#F59E0B"),
            "error": ("✕", "#F87171"),
        }
        for st in visible_steps:
            icon, color = icon_map.get(st["state"], ("•", "#E2E8F0"))
            txt_str = st["text"]
            if len(txt_str) > 78:
                txt_str = txt_str[:75] + "..."
            t_id = self.canvas.create_text(
                x1 + 16, cy,
                text=f"{icon}  {txt_str}",
                anchor="w",
                fill=color,
                font=("Segoe UI", 9, "bold" if st["state"] == "active" else "normal"),
            )
            self._feed_ids.append(t_id)
            cy += line_h

        if auto_hide_ms > 0:
            self._feed_clear_job = self.root.after(auto_hide_ms, self._clear_feed_now)

    def _draw_highlight_now(
        self,
        box: Optional[List[float]],
        label: str,
        color: str,
        duration_ms: int,
    ) -> None:
        self._clear_highlight_now()
        if not box or len(box) != 4:
            return

        x1 = int(box[0] * self.screen_w)
        y1 = int(box[1] * self.screen_h)
        x2 = int(box[2] * self.screen_w)
        y2 = int(box[3] * self.screen_h)

        outer = self.canvas.create_rectangle(
            x1 - 3, y1 - 3, x2 + 3, y2 + 3, outline=color, width=3
        )
        inner = self.canvas.create_rectangle(
            x1, y1, x2, y2, outline="#FFFFFF", width=1
        )
        self._highlight_ids.extend([outer, inner])

        if label:
            ly = max(24, y1 - 22)
            bg_rect = self.canvas.create_rectangle(
                x1, ly - 10, x1 + max(90, len(label) * 8 + 16), ly + 10,
                fill="#111827", outline=color, width=1,
            )
            txt = self.canvas.create_text(
                x1 + 8, ly, text=label, anchor="w", fill="#FFFFFF", font=("Segoe UI", 9, "bold")
            )
            self._highlight_ids.extend([bg_rect, txt])

        if duration_ms > 0:
            self._clear_job = self.root.after(duration_ms, self._clear_highlight_now)

    def _poll(self) -> None:
        try:
            while True:
                kind, data = self._queue.get_nowait()
                if kind == "status":
                    self.confirm_frame.pack_forget()
                    self.status_var.set(data["text"])
                    self.dot.config(fg=data["color"])
                elif kind == "set_goal":
                    self._current_goal = data["goal"]
                    self._steps = []
                    self._render_feed_now()
                elif kind == "add_step":
                    # Mark previous 'active' steps as 'done'
                    for s in self._steps:
                        if s["state"] == "active":
                            s["state"] = "done"
                    self._steps.append({"text": data["text"], "state": data["state"]})
                    self._render_feed_now(auto_hide_ms=data.get("auto_hide_ms", 0))
                elif kind == "clear_feed":
                    self._current_goal = ""
                    self._steps = []
                    self._clear_feed_now()
                elif kind == "highlight":
                    self._draw_highlight_now(
                        data["box"], data["label"], data["color"], data["duration_ms"]
                    )
                elif kind == "clear_highlight":
                    self._clear_highlight_now()
                elif kind == "confirm":
                    self.status_var.set(f"Confirm: {data['text']}")
                    self.dot.config(fg="#F59E0B")
                    self.confirm_frame.pack(side="left", padx=(0, 6))
                    self._steps.append({"text": f"Confirm? {data['text']}", "state": "warn"})
                    self._render_feed_now()
                    if data.get("box"):
                        self._draw_highlight_now(
                            data["box"], "Confirm Action?", "#F59E0B", duration_ms=0
                        )
                elif kind == "close":
                    self.root.destroy()
                    return
        except queue.Empty:
            pass

        self.root.after(30, self._poll)

    def run(self) -> None:
        self.root.mainloop()
