"""
Multi-Provider Async Open-Source AI Client (v2 — Persistent aiohttp Keep-Alive Pool).
Reuses TCP/TLS connections across multi-step loops (eliminating ~100-250ms handshake
overhead per step) and supports instant asyncio cancellation when the user hits Esc.
"""
from __future__ import annotations
import os
import re
import json
import base64
import asyncio
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import aiohttp


def load_local_env() -> None:
    """Loads key=value pairs from the project root .env file into os.environ."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and not os.environ.get(k):
                os.environ[k] = v
    except Exception:
        pass


def extract_json_object(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _decode_b64(data_b64: str) -> bytes:
    if "," in data_b64:
        data_b64 = data_b64.split(",", 1)[1]
    return base64.b64decode(data_b64)


class ProviderRouter:
    """
    Async multi-provider router with persistent HTTP keep-alive connection pooling:
      - Groq (open-source primary: whisper-large-v3-turbo + gpt-oss-20b / qwen3.8-27b)
      - OpenRouter (:free open-weights VLM fallback)
      - Gemini Flash Lite (seamless fallback when Groq/OpenRouter keys aren't set)
    """

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        openrouter_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
    ) -> None:
        load_local_env()
        provider_mode = os.environ.get("SKYDIVE_PROVIDER", "gemini").strip().lower()
        if provider_mode == "gemini":
            self.groq_key = ""
            self.openrouter_key = ""
        else:
            self.groq_key = (groq_api_key or os.environ.get("GROQ_API_KEY") or "").strip()
            self.openrouter_key = (openrouter_api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()
        self.gemini_key = (gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()

        self.groq_asr_model = os.environ.get("GROQ_ASR_MODEL", "whisper-large-v3-turbo")
        self.groq_text_model = os.environ.get("GROQ_TEXT_MODEL", "openai/gpt-oss-20b")
        self.groq_vision_model = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
        self.openrouter_vision_model = os.environ.get(
            "OPENROUTER_VISION_MODEL", "qwen/qwen2.5-vl-72b-instruct:free"
        )
        self.gemini_model = os.environ.get("GEMINI_SKYDIVE_MODEL", "gemini-3.5-flash-lite")
        self._http: Optional[aiohttp.ClientSession] = None
        self._gemini_client: Any = None

    def summary(self) -> str:
        active = []
        if self.groq_key:
            active.append(f"Groq({self.groq_text_model} + {self.groq_asr_model})")
        if self.openrouter_key:
            active.append(f"OpenRouter({self.openrouter_vision_model})")
        if self.gemini_key:
            active.append(f"Gemini({self.gemini_model})")
        return " | ".join(active) if active else "No API keys configured (Tier 0 Local Only)"

    async def _get_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            connector = aiohttp.TCPConnector(limit=10, keepalive_timeout=60)
            timeout = aiohttp.ClientTimeout(total=30)
            self._http = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self._http

    async def close(self) -> None:
        if self._http is not None and not self._http.closed:
            await self._http.close()

    def _get_gemini(self) -> Any:
        if self._gemini_client is None:
            from google import genai
            self._gemini_client = genai.Client(api_key=self.gemini_key)
        return self._gemini_client

    async def _post_json(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
        session = await self._get_http()
        async with session.post(url, headers=headers, json=payload) as resp:
            body = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} from {url}: {body[:300]}")
            return json.loads(body)

    # ── 1. Async Speech-to-Text (ASR) ───────────────────────────
    async def transcribe_audio(self, audio_b64: str, audio_mime: str = "audio/webm") -> Tuple[str, str]:
        audio_bytes = _decode_b64(audio_b64)
        clean_mime = audio_mime.split(";")[0].strip() or "audio/webm"
        ext = "wav" if "wav" in clean_mime else "webm"

        if self.groq_key:
            try:
                session = await self._get_http()
                form = aiohttp.FormData()
                form.add_field("model", self.groq_asr_model)
                form.add_field("language", "en")
                form.add_field("file", audio_bytes, filename=f"command.{ext}", content_type=clean_mime)
                async with session.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.groq_key}"},
                    data=form,
                ) as resp:
                    body = await resp.text()
                    if resp.status >= 400:
                        raise RuntimeError(f"Groq ASR HTTP {resp.status}: {body[:250]}")
                    data = json.loads(body)
                return str(data.get("text", "")).strip(), f"groq:{self.groq_asr_model}"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not self.gemini_key:
                    raise
                print(f"[Providers] Groq ASR failed ({exc}), falling back to Gemini.")

        if self.gemini_key:
            def _call_gemini_asr() -> str:
                from google.genai import types
                client = self._get_gemini()
                resp = client.models.generate_content(
                    model=self.gemini_model,
                    contents=[
                        types.Part.from_bytes(data=audio_bytes, mime_type=clean_mime),
                        "Transcribe this spoken user command verbatim. Return ONLY the plain transcript text.",
                    ],
                    config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=80),
                )
                return (resp.text or "").strip()

            text = await asyncio.to_thread(_call_gemini_asr)
            return text, f"gemini:{self.gemini_model}"

        raise RuntimeError("No ASR provider key configured. Add GROQ_API_KEY or GEMINI_API_KEY in .env.")

    def can_fuse_audio_uia(self) -> bool:
        """True when using Gemini single-model mode (allows 1-call fused Audio + UIA Text)."""
        return (not self.groq_key) and bool(self.gemini_key)

    async def plan_audio_uia(
        self,
        system_prompt: str,
        user_prompt: str,
        audio_b64: str,
        audio_mime: str = "audio/webm",
    ) -> Tuple[Dict[str, Any], str, int, int]:
        """Fused Step 1 (Gemini only): sends raw audio + ranked UIA text in ONE API call (0 images)."""
        if not self.gemini_key:
            raise RuntimeError("Fused Audio+UIA requires GEMINI_API_KEY.")

        audio_bytes = _decode_b64(audio_b64)
        clean_mime = audio_mime.split(";")[0].strip() or "audio/webm"

        def _call_fused() -> Tuple[Dict[str, Any], int, int]:
            from google.genai import types
            client = self._get_gemini()
            resp = client.models.generate_content(
                model=self.gemini_model,
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=clean_mime),
                    user_prompt,
                ],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.1,
                    max_output_tokens=280,
                ),
            )
            usage = getattr(resp, "usage_metadata", None)
            pt = int(getattr(usage, "prompt_token_count", 0) or 0)
            ct = int(getattr(usage, "candidates_token_count", 0) or 0)
            return extract_json_object(resp.text or "{}"), pt, ct

        parsed, pt, ct = await asyncio.to_thread(_call_fused)
        return parsed, f"gemini-fused:{self.gemini_model}", pt, ct

    # ── 2. Async Tier 1: Text-Only UIA Planning ─────────────────
    async def plan_text_uia(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[Dict[str, Any], str, int, int]:
        if self.groq_key:
            try:
                groq_payload: Dict[str, Any] = {
                    "model": self.groq_text_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.1,
                    "max_completion_tokens": 1024,
                }
                # gpt-oss reasoning models need low reasoning effort so they don't burn tokens before JSON
                if "gpt-oss" in self.groq_text_model.lower():
                    groq_payload["reasoning_effort"] = "low"
                else:
                    groq_payload["response_format"] = {"type": "json_object"}

                data = await self._post_json(
                    "https://api.groq.com/openai/v1/chat/completions",
                    {"Authorization": f"Bearer {self.groq_key}", "User-Agent": "Skydive/2.0"},
                    groq_payload,
                )
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                return (
                    extract_json_object(content),
                    f"groq:{self.groq_text_model}",
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not self.gemini_key and not self.openrouter_key:
                    raise
                print(f"[Providers] Groq Tier-1 failed ({exc}), trying fallback.")

        if self.gemini_key:
            def _call_gemini_text() -> Tuple[Dict[str, Any], int, int]:
                from google.genai import types
                client = self._get_gemini()
                resp = client.models.generate_content(
                    model=self.gemini_model,
                    contents=[user_prompt],
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        temperature=0.1,
                        max_output_tokens=260,
                    ),
                )
                usage = getattr(resp, "usage_metadata", None)
                pt = int(getattr(usage, "prompt_token_count", 0) or 0)
                ct = int(getattr(usage, "candidates_token_count", 0) or 0)
                return extract_json_object(resp.text or "{}"), pt, ct

            parsed, pt, ct = await asyncio.to_thread(_call_gemini_text)
            return parsed, f"gemini-text:{self.gemini_model}", pt, ct

        raise RuntimeError("No Tier-1 LLM provider configured. Add GROQ_API_KEY or GEMINI_API_KEY.")

    # ── 3. Async Tier 2: Vision Fallback ────────────────────────
    async def plan_vision_fallback(
        self,
        system_prompt: str,
        user_prompt: str,
        image_b64: str,
    ) -> Tuple[Dict[str, Any], str, int, int]:
        data_uri = f"data:image/jpeg;base64,{image_b64}"

        if self.openrouter_key:
            try:
                data = await self._post_json(
                    "https://openrouter.ai/api/v1/chat/completions",
                    {
                        "Authorization": f"Bearer {self.openrouter_key}",
                        "HTTP-Referer": "https://github.com/yuviiitm26/av-voice-pipeline",
                        "X-Title": "Skydive Open-Source Desktop Agent",
                    },
                    {
                        "model": self.openrouter_vision_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": user_prompt},
                                    {"type": "image_url", "image_url": {"url": data_uri}},
                                ],
                            },
                        ],
                        "temperature": 0.1,
                        "max_tokens": 280,
                    },
                )
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                return (
                    extract_json_object(content),
                    f"openrouter:{self.openrouter_vision_model}",
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[Providers] OpenRouter Vision failed ({exc}), trying fallback.")

        if self.groq_key:
            try:
                data = await self._post_json(
                    "https://api.groq.com/openai/v1/chat/completions",
                    {"Authorization": f"Bearer {self.groq_key}", "User-Agent": "Skydive/2.0"},
                    {
                        "model": self.groq_vision_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": user_prompt},
                                    {"type": "image_url", "image_url": {"url": data_uri}},
                                ],
                            },
                        ],
                        "response_format": {"type": "json_object"},
                        "temperature": 0.1,
                        "max_tokens": 280,
                    },
                )
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                return (
                    extract_json_object(content),
                    f"groq-vision:{self.groq_vision_model}",
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[Providers] Groq Vision failed ({exc}), trying fallback.")

        if self.gemini_key:
            def _call_gemini_vision() -> Tuple[Dict[str, Any], int, int]:
                from google.genai import types
                client = self._get_gemini()
                img_bytes = _decode_b64(image_b64)
                resp = client.models.generate_content(
                    model=self.gemini_model,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                        user_prompt,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        temperature=0.1,
                        max_output_tokens=280,
                    ),
                )
                usage = getattr(resp, "usage_metadata", None)
                pt = int(getattr(usage, "prompt_token_count", 0) or 0)
                ct = int(getattr(usage, "candidates_token_count", 0) or 0)
                return extract_json_object(resp.text or "{}"), pt, ct

            parsed, pt, ct = await asyncio.to_thread(_call_gemini_vision)
            return parsed, f"gemini-vision:{self.gemini_model}", pt, ct

        raise RuntimeError("No Vision fallback provider configured.")
