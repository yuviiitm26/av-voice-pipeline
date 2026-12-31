import sys
import os
# Ensure the root directory is in the path so av_pipeline imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import time
import gradio as gr
from PIL import ImageGrab
from gradio_client import Client, handle_file

# Inject a pre-compiled FFmpeg binary into the Windows PATH so Gradio can process browser audio
try:
    import imageio_ffmpeg
    ffmpeg_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ["PATH"] += os.pathsep + ffmpeg_dir
except ImportError:
    print("Warning: imageio_ffmpeg not installed. Gradio may fail to process mic audio.")

# Default URL, user can override it in the UI
DEFAULT_SERVER_URL = "https://<your-colab-or-kaggle-url>.gradio.live"


def execute_payload(payload_json):
    import pyautogui
    try:
        if isinstance(payload_json, str):
            data = json.loads(payload_json)
        else:
            data = payload_json

        metadata = data.get("metadata", {})
        norm_pos = metadata.get("norm_pos", [0.0, 0.0])
        action = str(metadata.get("action", "")).lower()

        nx, ny = float(norm_pos[0]), float(norm_pos[1])
        sw, sh = pyautogui.size()
        abs_x = int(nx * sw)
        abs_y = int(ny * sh)

        if action in ("click", "launch_app", "close_app"):
            if nx > 0.0 or ny > 0.0:
                print(f"[Actuator] Executing {action} at ({abs_x}, {abs_y})")
                pyautogui.moveTo(abs_x, abs_y, duration=0.15)
                pyautogui.click()
                return f"Clicked at ({abs_x}, {abs_y})"
            return "No target coordinates found to click."

        if action in ("type", "type_text"):
            text_to_type = metadata.get("text", "")
            if nx > 0.0 or ny > 0.0:
                pyautogui.moveTo(abs_x, abs_y, duration=0.15)
                pyautogui.click()
                time.sleep(0.1)
            if text_to_type:
                print(f"[Actuator] Typing: {text_to_type!r}")
                pyautogui.write(text_to_type, interval=0.03)
                return f"Typed '{text_to_type}'" + (f" at ({abs_x}, {abs_y})" if (nx > 0.0 or ny > 0.0) else "")
            return "No text provided to type."

        if action == "scroll":
            delta = int(metadata.get("delta", -240))
            if nx > 0.0 or ny > 0.0:
                pyautogui.moveTo(abs_x, abs_y, duration=0.15)
            pyautogui.scroll(delta)
            return f"Scrolled by {delta}"

        return f"No action executed ({action or 'no_action'})."
    except Exception as e:
        return f"Error executing payload: {e}"


def process_command(audio_filepath, server_url):
    if not audio_filepath:
        return "No audio provided."
    if "<your-colab-or-kaggle-url>" in server_url or not server_url.strip():
        return "Please paste your active Colab Pro / Kaggle Gradio URL above!"

    print("Taking screenshot of local machine...")
    pil_img = ImageGrab.grab(all_screens=True)  # Ensure multi-monitor support
    screen_path = "temp_screen.jpg"
    pil_img.save(screen_path, format="JPEG", quality=85, optimize=True)

    print(f"Sending to Cloud GPU: {server_url}")
    try:
        client = Client(server_url.strip())
        t0 = time.time()
        result = client.predict(
            audio_path=handle_file(audio_filepath),
            image_path=handle_file(screen_path),
            api_name="/evaluate",
        )
        decision_json, payload_json = result
        latency = time.time() - t0

        dec = decision_json if isinstance(decision_json, dict) else json.loads(decision_json)
        pay = payload_json if isinstance(payload_json, dict) else json.loads(payload_json)
        meta = pay.get("metadata", {})

        transcript = meta.get("transcript", "(unknown)")
        method = meta.get("grounding_method", "unknown")
        reasoning = dec.get("reasoning", "")

        exec_msg = execute_payload(pay)
        return (
            f"Transcript: {transcript}\n"
            f"Cloud GPU Latency: {latency:.2f}s | Method: {method}\n"
            f"Action: {dec.get('action')} on {dec.get('target')}\n"
            f"Reasoning: {reasoning}\n"
            f"Actuator: {exec_msg}"
        )
    except Exception as e:
        return f"Error connecting to Cloud GPU server: {e}"


with gr.Blocks(title="JEV Thin Client", theme=gr.themes.Soft()) as app:
    gr.Markdown("# 🎙️ JEV AI Web Client")
    gr.Markdown(
        "Run this locally! It records your voice in the browser, captures your physical screen, "
        "and sends both to your **Colab Pro** (or Kaggle) GPU server for fast ASR + VLM control."
    )

    with gr.Row():
        url_input = gr.Textbox(
            label="Cloud GPU Server URL (Paste the *.gradio.live URL from Colab Pro)",
            value=DEFAULT_SERVER_URL,
        )

    with gr.Row():
        audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Voice Command")

    btn = gr.Button("Send Command to AI", variant="primary")
    out = gr.Textbox(label="Result Logs", lines=6)

    btn.click(process_command, inputs=[audio_in, url_input], outputs=[out])

if __name__ == "__main__":
    print("Starting Local Web Client...")
    app.launch(server_name="127.0.0.1", server_port=7861, inbrowser=True)
