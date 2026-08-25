from __future__ import annotations

import base64
from pathlib import Path

import httpx

from jarvis.config import Settings
from jarvis.core.errors import LLMError

GEMINI_GENERATE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

TRANSCRIBE_PROMPT = (
    "Transcribe this audio recording exactly. Reply ONLY with the transcript text. "
    "If the audio contains no speech, reply with an empty string."
)


class GeminiSTT:
    FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self._transport = transport

    def transcribe(self, wav_path: Path) -> str:
        if not self.settings.gemini_api_key:
            raise LLMError(
                "GEMINI_API_KEY is required for speech-to-text.", kind="auth"
            )
        if not wav_path.is_file():
            raise LLMError(f"Audio file missing: {wav_path}", kind="invalid_params")
        audio_b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": TRANSCRIBE_PROMPT},
                        {
                            "inline_data": {
                                "mime_type": "audio/wav",
                                "data": audio_b64,
                            }
                        },
                    ]
                }
            ]
        }
        primary = self._stt_model()
        candidates = [primary] + [m for m in self.FALLBACK_MODELS if m != primary]
        last_error: LLMError | None = None
        for model in candidates:
            try:
                return self._transcribe_with_model(model, payload)
            except LLMError as exc:
                if exc.kind == "rate_limit":
                    last_error = exc
                    continue
                raise
        raise LLMError(
            "Speech-to-text unavailable: all Gemini models exhausted their daily quota.",
            kind="rate_limit",
        ) from last_error

    def _transcribe_with_model(self, model: str, payload: dict) -> str:
        url = GEMINI_GENERATE_URL.format(model=model)
        try:
            with httpx.Client(timeout=30.0, transport=self._transport) as client:
                response = client.post(
                    url,
                    json=payload,
                    headers={"x-goog-api-key": self.settings.gemini_api_key},
                )
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise LLMError(
                f"Could not reach Gemini STT service: {exc}", kind="network"
            ) from exc

        if response.status_code == 429:
            raise LLMError("Gemini STT rate limit hit.", kind="rate_limit")
        if response.status_code in {401, 403}:
            raise LLMError("Gemini rejected the API key for STT.", kind="auth")
        if response.status_code >= 400:
            raise LLMError(
                f"Gemini STT error HTTP {response.status_code}: {response.text[:200]}",
                kind="api",
            )

        data = response.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError):
            raise LLMError("Gemini STT returned an unexpected response shape.", kind="internal")
        return text

    def _stt_model(self) -> str:
        model = self.settings.model
        if model.startswith(("gpt-",)):
            return "gemini-3.6-flash"
        return model
