import sys
import os
# Ensure the root directory is in the path so av_pipeline imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import gradio as gr

from av_pipeline.audio import StreamingASREngine
from av_pipeline.brain import JevBrainRouter
from av_pipeline.vision import PixelJevGrounder, ActionSerializer
from av_pipeline.vlm import QwenVLMController


def build_api_server():
    print("Initializing Cloud AI Models...")

    # 1. ASR: Faster-Whisper (large-v3-turbo on CUDA) with automatic fallback
    _asr = StreamingASREngine(device="cuda")
    _asr.load_model()

    # 2. Unified VLM Brain + Visual Grounder (Qwen2.5-VL-7B-Instruct on Colab Pro GPU)
    use_vlm = os.environ.get("USE_VLM", "1") == "1"
    _vlm = QwenVLMController(device="cuda") if use_vlm else None
    vlm_ready = _vlm.load_model() if _vlm is not None else False

    # 3. Lightweight fallback Brain + Grounder (used if VLM is disabled or unavailable)
    _jev = None if vlm_ready else JevBrainRouter()
    _grounder = None if vlm_ready else PixelJevGrounder()
    _serializer = ActionSerializer()

    mode_label = f"VLM ({_vlm.model_id})" if vlm_ready else "YOLO + EasyOCR + JevRouter"
    print(f"[Server] Ready! ASR={_asr.backend} | Brain+Vision={mode_label}")

    def process_cloud_request(audio_path, image_path):
        if audio_path is None or image_path is None:
            return "{}", "{}"

        # 1. Load the screenshot sent by the client
        screen_img = cv2.imread(image_path)
        if screen_img is None:
            return "{}", "{}"

        # 2. Load and resample audio sent by the client
        import soundfile as sf
        import librosa
        audio_f32, sr_in = sf.read(audio_path, dtype="float32")
        if audio_f32.ndim > 1:
            audio_f32 = audio_f32.mean(axis=1)
        if sr_in != 16000:
            audio_f32 = librosa.resample(audio_f32, orig_sr=sr_in, target_sr=16000)

        # 3. Transcribe speech
        asr_res = _asr.transcribe(audio_f32)
        transcript = asr_res["text"]
        print(f"[ASR] ({asr_res['total_duration_ms']:.0f}ms) Transcript: {transcript!r}")

        # 4. Decision + Visual Grounding
        text_to_type = ""
        scroll_delta = -240
        if vlm_ready and _vlm is not None:
            decision, grounding, text_to_type, scroll_delta = _vlm.evaluate_and_ground(
                screen_img, transcript
            )
        else:
            decision = _jev.evaluate(transcript)  # type: ignore
            grounding = _grounder.ground(screen_img, transcript)  # type: ignore

        # 5. Serialize Win32 action payload + attach helpful metadata
        payload = _serializer.serialize_decision(
            decision,
            grounding,
            text_to_type=text_to_type,
            scroll_delta=scroll_delta,
        )
        payload.metadata["transcript"] = transcript
        payload.metadata["asr_model"] = asr_res["model_used"]
        payload.metadata["grounding_method"] = grounding.get("method", "unknown")
        payload.metadata["target_element"] = grounding.get("target", "")

        return decision.model_dump_json(), payload.model_dump_json()

    # Create a headless Gradio API
    with gr.Blocks() as app:
        gr.Markdown(f"## JEV AI Cloud Brain API\n**ASR:** `{_asr.backend}` | **Brain & Vision:** `{mode_label}`")
        with gr.Row():
            audio_in = gr.Audio(type="filepath")
            image_in = gr.Image(type="filepath")
        with gr.Row():
            decision_out = gr.JSON()
            payload_out = gr.JSON()

        btn = gr.Button("Process")
        btn.click(
            process_cloud_request,
            inputs=[audio_in, image_in],
            outputs=[decision_out, payload_out],
            api_name="evaluate",
        )

    return app


if __name__ == "__main__":
    app = build_api_server()
    app.launch(share=True)  # share=True exposes it so the local Windows client can connect
