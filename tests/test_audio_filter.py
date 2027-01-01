import io
import wave
import base64
import numpy as np

from skydive.audio_filter import filter_transcript, is_likely_speech_wav


def _make_wav_b64(samples: np.ndarray, sr: int = 16000) -> str:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_audio_filter_rejects_silence_and_short_clicks():
    sr = 16000
    silence = np.zeros(sr, dtype=np.float32)
    ok, reason = is_likely_speech_wav(_make_wav_b64(silence, sr))
    assert ok is False and "silence" in reason

    click = np.ones(int(sr * 0.10), dtype=np.float32) * 0.5
    ok2, reason2 = is_likely_speech_wav(_make_wav_b64(click, sr))
    assert ok2 is False and "too_short" in reason2


def test_audio_filter_rejects_60hz_fan_hum_and_white_noise():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    hum = 0.25 * np.sin(2 * np.pi * 60.0 * t)
    ok, reason = is_likely_speech_wav(_make_wav_b64(hum, sr))
    assert ok is False and "non_speech_band" in reason

    rng = np.random.default_rng(42)
    white = rng.normal(0, 0.2, sr)
    ok2, _ = is_likely_speech_wav(_make_wav_b64(white, sr))
    assert ok2 is False


def test_audio_filter_accepts_modulated_speech_band():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # Syllabic amplitude-modulated 800 Hz + 1400 Hz speech-band signal
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * 3.0 * t))
    speech = envelope * (0.25 * np.sin(2 * np.pi * 800.0 * t) + 0.15 * np.sin(2 * np.pi * 1400.0 * t))
    ok, reason = is_likely_speech_wav(_make_wav_b64(speech, sr))
    assert ok is True and "speech_ok" in reason


def test_transcript_filter_drops_hallucinations_and_enforces_wake_word():
    assert filter_transcript("Thank you.")[0] is None
    assert filter_transcript("Thanks for watching!")[0] is None
    assert filter_transcript("um")[0] is None

    # Normal mode passes real commands
    cmd, _ = filter_transcript("open notepad", require_wake_word=False)
    assert cmd == "open notepad"

    # Wake-word mode rejects background chatter, strips wake word, and always allows "stop"
    assert filter_transcript("pass me the water", require_wake_word=True)[0] is None
    cmd2, _ = filter_transcript("Hey Skydive, open notepad", require_wake_word=True)
    assert cmd2 == "open notepad"
    stop_cmd, reason = filter_transcript("Stop!", require_wake_word=True)
    assert stop_cmd == "stop" and reason == "stop_bypass"
