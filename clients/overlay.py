"""
Transparent, click-through Windows overlay HUD for Skydive Mode.
Displays:
  - A compact floating status pill at top-center with STOP (Esc) button
  - Glowing highlight boxes + labels over target UI elements before clicking / in tutor mode
  - Inline Approve / Cancel buttons when the Jev Safety Gate flags a destructive action
"""
from __future__ import annotations
import queue
import tkinter as tk
from typing import Callable, List, Optional, Tuple


TRANSPARENT_KEY = "#010203"


class SkydiveOverlay:
    def __init__(
        self,
        on_stop: Optional[Callable[[], None]] = None,
        on_confirm: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._on_stop = on_stop
        self._on_confirm = on_confirm
        self._queue: "queue.Queue[Tuple[str, dict]]" = queue.Queue()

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

        # Full-screen transparent canvas for highlight boxes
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

        # Floating top-center HUD pill (opaque so user can click STOP / Approve / Cancel)
        self.pill = tk.Frame(self.root, bg="#111827", highlightbackground="#38BDF8", highlightthickness=2)
        self.pill.place(relx=0.5, y=14, anchor="n")

        self.dot = tk.Label(self.pill, text="●", fg="#38BDF8", bg="#111827", font=("Segoe UI", 11, "bold"))
        self.dot.pack(side="left", padx=(10, 4), pady=6)

        self.status_var = tk.StringVar(value="Skydive: Ready (Open http://127.0.0.1:7862)")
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

        # Outer glow + crisp inner rectangle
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
