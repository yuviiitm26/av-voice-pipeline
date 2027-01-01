"""
Layers 3, 4 & 5 of the Noise-Immune Voice Pipeline (<1 ms local, $0 API):
  - Layer 3: Pure-NumPy FFT Speech-Band (300-3400 Hz) + Steady-Noise Rejection before ASR
  - Layer 4: Whisper Hallucination & Filler Transcript Filter
  - Layer 5: Optional Wake-Word Guard ("Skydive" / "Hey Skydive" / "Computer") with "stop" safety bypass
"""
from __future__ import annotations
import io
import re
import wave
import base64
from typing import Optional, Tuple

import numpy as np


_HALLUCINATIONS = {
    "thank you", "thanks", "thank you very much", "thanks for watching",
    "thank you for watching", "subscribe", "like and subscribe",
    "you", "bye", "bye bye", "goodbye", "mbc", "mbc news",
    "subtitle", "subtitles", "subtitles by", "amaraorg", "amara org",
    "um", "uh", "hmm", "hm", "ah", "oh", "eh", "mm", "mhm", "okay", "ok",
    "okay so", "ok so", "so", "well", "yeah", "yes", "no", "hey", "hello", "hi",
}

_STOP_WORDS = {"stop", "cancel", "abort", "halt", "stop it", "stop now"}

_WAKE_WORD_RE = re.compile(
    r"^(?:(?:hey|ok|okay|hi)\s+)?(?:skydive|sky dive|skidive|computer)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)


def _decode_b64(data_b64: str) -> bytes:
    if "," in data_b64:
        data_b64 = data_b64.split(",", 1)[1]
    return base64.b64decode(data_b64)


def is_likely_speech_wav(
    audio_b64: str,
    audio_mime: str = "audio/wav",
) -> Tuple[bool, str]:
    """
    Fast (<1 ms) spectral & temporal pre-flight check on 16-bit PCM WAV clips.
    Rejects silence, 50/60 Hz fan/AC hum, ultra-short keyboard clicks, and flat white noise
    BEFORE spending any network/ASR API call.
    """
    if "wav" not in (audio_mime or "").lower():
        return True, "non_wav_passthrough"

    try:
        raw = _decode_b64(audio_b64)
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            sampwidth = wf.getsampwidth()
            channels = wf.getnchannels()
            pcm_bytes = wf.readframes(n_frames)
    except Exception:
        return True, "wav_parse_fallback"

    if sampwidth != 2 or sr <= 0 or n_frames == 0:
        return True, "unsupported_wav_format"

    duration_s = n_frames / float(sr)
    if duration_s < 0.25:
        return False, f"too_short ({duration_s:.2f}s)"

    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms < 0.005:
        return False, f"silence (rms={rms:.4f})"

    # 1. Speech-band energy ratio (120 - 3400 Hz) via FFT
    spectrum = np.abs(np.fft.rfft(samples)) ** 2
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    total_energy = float(np.sum(spectrum)) + 1e-12
    speech_mask = (freqs >= 120.0) & (freqs <= 3400.0)
    speech_ratio = float(np.sum(spectrum[speech_mask])) / total_energy

    if speech_ratio < 0.35:
        return False, f"non_speech_band (speech_ratio={speech_ratio:.2f})"

    # 2. Temporal modulation / active-frame check (rejects steady fan hum or flat white noise)
    frame_len = max(1, int(sr * 0.05))  # 50 ms frames
    n_blocks = len(samples) // frame_len
    if n_blocks >= 4:
        blocks = samples[: n_blocks * frame_len].reshape(n_blocks, frame_len)
        frame_rms = np.sqrt(np.mean(blocks ** 2, axis=1))
        peak_rms = float(np.max(frame_rms))
        median_rms = float(np.median(frame_rms)) + 1e-6
        # Steady constant hum/white noise has almost flat frame RMS (ratio ~1.0-1.15)
        # while real speech has clear syllable peaks vs pauses/troughs
        if peak_rms / median_rms < 1.18 and speech_ratio < 0.72:
            return False, f"steady_noise (peak/med={peak_rms/median_rms:.2f})"

    return True, f"speech_ok (dur={duration_s:.2f}s, ratio={speech_ratio:.2f})"


def filter_transcript(
    text: str,
    require_wake_word: bool = False,
) -> Tuple[Optional[str], str]:
    """
    Filters Whisper hallucinations, filler sounds, and enforces optional Wake-Word gating.
    Returns (cleaned_command_or_None, reason).
    """
    raw = (text or "").strip()
    if not raw:
        return None, "empty"

    normalized = re.sub(r"[^\w\s]", "", raw.lower()).strip()
    normalized = re.sub(r"\s{2,}", " ", normalized)
    if not normalized or len(normalized) < 2:
        return None, "too_short"

    # Safety override: stop/cancel ALWAYS bypasses wake-word and hallucination filters
    if normalized in _STOP_WORDS:
        return normalized, "stop_bypass"

    if normalized in _HALLUCINATIONS:
        return None, f"hallucination:{normalized}"

    if require_wake_word:
        m = _WAKE_WORD_RE.match(raw)
        if not m:
            return None, "missing_wake_word"
        remainder = raw[m.end():].strip()
        if not remainder:
            return None, "wake_word_only"
        return remainder, "wake_word_matched"

    return raw, "ok"
