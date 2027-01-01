# Skydive — Low-Cost 4-Tier Voice Desktop Automation Engine

A modular, noise-immune, real-time voice desktop agent for Windows designed around a single systems-engineering thesis:

> **OS-native Accessibility Trees (Windows UIA) + deterministic local routing + targeted Vision fallback beat brute-force continuous-video VLM wrappers in precision, safety, and cost—even on an Intel i3 / 8 GB RAM laptop.**

---

## System Architecture

Instead of streaming continuous video frames to an expensive frontier model, every voice command passes through a **5-layer local noise gate (`<2 ms`)** and a **4-tier closed-loop cascade**:

```mermaid
flowchart TD
    MIC["Mic Input (Browser Audio-Thread VAD)\n120-3400Hz Bandpass + Adaptive Noise Floor + 350ms Pre-Roll"]
    GATE["Local Pre-Flight Audio Gate (<1ms | $0)\nFFT Speech-Band Ratio + Modulation + Hallucination & Wake-Word Filter"]
    T0{"Tier 0: Local Fast-Path\nHotkeys, Scroll, Stop, Apps/Sites\n(<1ms | $0)"}
    UIA["Deep Windows UIA Scanner (Depth 14, <=180ms)\nGoal-Aware Top-35 Ranking + @(x%,y%) Hints + BLAKE2b State Hash"]
    T1["Tier 1: Text-Only UIA Planning (0 Image Tokens)\nOS-Exact Bounding Boxes + <untrusted_ui_elements> Isolation"]
    LOOP{"UI State Changed?\n(Closed-Loop Hash Check)"}
    T2["Tier 2: Vision Fallback (Only on UIA Miss / Stall)\nmss 960px JPEG + Set-of-Mark (SoM) Coordinate Anchors"]
    POL["Deterministic Safety Policy (<1ms, pytest-verified)\nDestructive Rules + Goal-Bound Shell/App Allowlist"]
    ACT["Per-Monitor DPI-Aware Execution\nTransparent HUD + Web Speech Reply + PyAutoGUI + Focus Waiter + Esc Kill-Switch"]

    MIC --> GATE --> T0
    T0 -->|"Matched"| POL
    T0 -->|"Needs UI Reasoning"| UIA --> T1 --> LOOP
    LOOP -->|"Yes"| POL
    LOOP -->|"Stall / Unlabeled Icon"| T2 --> POL
    POL --> ACT
    ACT -->|"Verify Focus & Re-Observe"| UIA
```

---

## Key Engineering Highlights

- **Zero Continuous Video / Zero Heavy Local GPU:** Idle state sends **0 bytes** over the network. Tier 0 sends **0 API calls**, Tier 1 sends **0 images** (compact OS-exact UIA text list), and Tier 2 captures a single `960px` Set-of-Mark JPEG only when UIA misses or a click stalls.
- **5-Layer Noise-Immune Voice Pipeline ([audio_filter.py](skydive/audio_filter.py), [index.html](web/index.html)):**
  1. Hardware-rate `120–3400 Hz` Web Audio `BiquadFilterNode` bandpass (cuts 50/60 Hz fan/AC hum & keyboard clicks).
  2. Adaptive ambient room noise-floor EMA + `≥ 150 ms` minimum voiced duration + `350 ms` PCM pre-roll ring buffer (no clipped first syllables).
  3. Pure-NumPy `<1 ms` FFT speech-band & temporal modulation check before spending an ASR call.
  4. Whisper/ASR hallucination & conversational filler filter (`"Thank you."`, `"you"`, `"okay"`, etc.).
  5. Optional **Wake-Word Guard (`"Skydive ..."`)** with an unconditional `"stop"` / `"cancel"` safety bypass.
- **Closed-Loop Recovery & Windows Systems Hardening:**
  - **Per-Monitor DPI Awareness** (`SetProcessDpiAwareness(2)`) so `uiautomation`, `mss`, `tkinter`, and `pyautogui` share the exact 1:1 physical pixel grid on 125%/150% scaled laptops.
  - **Event-Driven Focus Waiter** ([focus.py](skydive/focus.py)) polls `GetForegroundWindow()` after app launches instead of blind sleeps.
  - **BLAKE2b UIA State Hashing** detects stalled clicks and automatically escalates Tier 1 → Tier 2 Vision.
  - **Prompt-Injection Defense** ([policy.py](skydive/policy.py)) wraps scraped UI labels in `<untrusted_ui_elements>` and blocks unrequested shell launches (`powershell`, `cmd`, `Win+R`) unless explicitly asked for in the user's original goal.

---

## Empirical Benchmark (Measured on Intel i3-12th Gen / 8 GB RAM)

Generated directly from real desktop runs via `python -m skydive.report` (48 steps, Gemini single-model mode):

| Tier | Steps | Share | Mean Latency | p50 | p95 | Mean UIA | Mean LLM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier0_local` | 1 | 2.1% | 5,440.9 ms* | 5,440.9 ms | 5,440.9 ms | 0.0 ms | 5,223.8 ms |
| `tier1_uia_llm` | 28 | 58.3% | **2,170.4 ms** | **2,161.5 ms** | 3,864.7 ms | **99.0 ms** | 2,064.9 ms |
| `tier2_vision` | 19 | 39.6% | 3,508.4 ms | 3,357.2 ms | 5,449.2 ms | 104.7 ms | 3,149.5 ms |

**Key Takeaway from Profiling:**
- **Tier 1 (UIA + Text)** is **1.6× faster** than **Tier 2 (Vision)** with OS-exact click accuracy.
- **95% of latency is cloud LLM inference (`~2.0–3.1s`)**, while local Windows UIA scanning averages **`99 ms`** (`3.5%` of total time)—proving via Amdahl's Law that optimizing local Python/UIA in Rust/C++ is premature compared to faster inference providers (`SKYDIVE_PROVIDER=auto` with Groq LPU).
- *\*In Gemini-only voice mode, `tier0_local` reflects initial cloud audio transcription latency; typed or browser-speech Tier 0 commands execute in `<1 ms`.*

---

## Architecture Decision Record (ADR)

| Engineering Challenge | Why Naive Approach Failed | Engineered Solution |
| :--- | :--- | :--- |
| **VLM pixel guessing drifts & costs tokens** | Full-screen vision calls every step took 3–5s and missed small controls. | **Windows UIA Tier 1** extracts exact OS bounding boxes in `~99 ms` and sends top-35 ranked text labels (`0` image tokens). |
| **Intel Smart Mic MME driver crash** | PortAudio / `sounddevice` crashed with `PaErrorCode -9999` on local mic loops. | **Browser Web Audio API bridge** (`web/index.html`) with audio-thread `ScriptProcessorNode` (runs continuously in background tabs). |
| **Background noise triggering ghost actions** | Fixed RMS VAD fired on fan hum, keyboard clicks, and Whisper hallucinations. | **5-Layer Local Audio Gate** (`120–3400 Hz` bandpass + adaptive floor + `<1 ms` FFT pre-filter + hallucination & wake-word filter). |
| **DPI scaling & focus race conditions** | 125% Windows scaling shifted clicks; blind `sleep(0.45)` typed before Notepad opened. | **`SetProcessDpiAwareness(2)`** at boot + event-driven **`GetForegroundWindow()`** focus waiter. |
| **Prompt injection via webpage UI labels** | Malicious button text scraped by UIA can instruct the LLM to open a shell. | **`<untrusted_ui_elements>`** isolation + deterministic **goal-bound shell allowlist** in `policy.py`. |

---

## Quick Start (Windows 10 / 11)

```powershell
# 1. Install minimal dependencies (no PyTorch or GPU required)
pip install -r requirements.txt

# 2. Configure your free API key
copy .env.example .env
# Add GEMINI_API_KEY=... inside .env (free at https://aistudio.google.com/apikey)

# 3. Launch Skydive (Transparent HUD + http://127.0.0.1:7862)
python app.py
```

### Testing & Benchmarking

```powershell
# Run the full 25-test unit suite (<1.5s)
pytest -v

# Generate a live Markdown benchmark report from benchmarks/telemetry.jsonl
python -m skydive.report
```

---

## Project Structure

```text
├── .github/workflows/ci.yml   # GitHub Actions CI running pytest on every push/PR
├── .env.example               # Safe API key template
├── pyproject.toml             # pytest configuration
├── requirements.txt           # Minimal runtime & test dependencies
├── app.py                     # Single clean entrypoint (DPI-aware HUD + local WS server)
├── skydive/
│   ├── models.py              # Pydantic data contracts (UIElement, ActionStep, PolicyVerdict, Telemetry)
│   ├── audio_filter.py        # Local FFT speech pre-filter, hallucination filter & wake-word guard
│   ├── router.py              # Tier 0 deterministic local router (<1 ms, $0)
│   ├── uia_scanner.py         # Deep Windows UIA scanner, goal-aware ranking & BLAKE2b state hash
│   ├── llm_providers.py       # Persistent async aiohttp keep-alive router (Gemini + optional Groq/OpenRouter)
│   ├── policy.py              # Deterministic safety & prompt-injection policy engine
│   ├── agent.py               # 4-tier closed-loop cascade orchestrator + stall recovery
│   ├── capture.py             # Fast mss screen capture + Set-of-Mark (SoM) overlay
│   ├── focus.py               # Event-driven Win32 foreground focus waiter
│   ├── actuator.py            # PyAutoGUI executor + address-bar clear + native launcher
│   ├── overlay.py             # Transparent click-through Windows HUD + floating step feed
│   └── report.py              # Empirical benchmark & Markdown table generator
├── web/
│   └── index.html             # Separated browser mic (adaptive VAD + live meter + Web Speech TTS)
└── tests/                     # 25 automated pytest unit tests
```

## License

MIT
