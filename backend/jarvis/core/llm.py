from __future__ import annotations

import logging
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from jarvis.config import Settings
from jarvis.core.errors import LLMError

logger = logging.getLogger("jarvis.llm")


GEMINI_OPENAI_COMPAT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
GEMINI_FALLBACK_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]


def _is_daily_quota_exhausted(exc: Exception) -> bool:
    body = ""
    response = getattr(exc, "response", None)
    if response is not None:
        body = getattr(response, "text", "") or ""
    return "GenerateRequestsPerDay" in body or (
        "RESOURCE_EXHAUSTED" in body and "generate_content_free_tier_requests" in body
    )


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: AsyncOpenAI | None = None

    @property
    def model_name(self) -> str:
        if self.settings.provider == "gemini" and self.settings.model.startswith("gpt"):
            return DEFAULT_GEMINI_MODEL
        return self.settings.model

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            if self.settings.provider == "gemini":
                if not self.settings.gemini_api_key:
                    raise LLMError(
                        "GEMINI_API_KEY is not configured. Create a free key at "
                        "https://aistudio.google.com/apikey and add it to .env.",
                        kind="auth",
                    )
                self._client = AsyncOpenAI(
                    api_key=self.settings.gemini_api_key,
                    base_url=GEMINI_OPENAI_COMPAT_BASE,
                )
                return self._client
            if not self.settings.openai_api_key:
                raise LLMError(
                    "OPENAI_API_KEY is not configured. Add it to your .env file.",
                    kind="auth",
                )
            self._client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        return self._client

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        temperature: float = 0.4,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools

        candidates = [self.model_name]
        if self.settings.provider == "gemini":
            candidates += [m for m in GEMINI_FALLBACK_MODELS if m != self.model_name]

        last_error: LLMError | None = None
        for model in candidates:
            try:
                return await self._chat_once(model, **kwargs)
            except RateLimitError as exc:
                if self.settings.provider == "gemini" and _is_daily_quota_exhausted(exc):
                    logger.warning(
                        "model %s daily quota exhausted; failing over to next model", model
                    )
                    last_error = LLMError(
                        f"{model} daily quota exhausted.", kind="rate_limit"
                    )
                    continue
                raise self._map_exception(exc) from exc
            except Exception as exc:
                raise self._map_exception(exc) from exc

        raise LLMError(
            "All Gemini models have exhausted their free-tier daily quota. "
            "Wait for the reset or enable billing at https://ai.dev/rate-limit.",
            kind="rate_limit",
        ) from last_error

    async def _chat_once(self, model: str, **kwargs: Any) -> Any:
        return await self.client.chat.completions.create(model=model, **kwargs)

    def _map_exception(self, exc: Exception) -> LLMError:
        if isinstance(exc, AuthenticationError):
            return LLMError(
                "OpenAI rejected the API key. Check OPENAI_API_KEY.",
                kind="auth",
                detail=str(exc),
            )
        if isinstance(exc, RateLimitError):
            body = ""
            response = getattr(exc, "response", None)
            if response is not None:
                body = getattr(response, "text", "") or ""
            if "insufficient_quota" in body or "credit_balance" in body:
                return LLMError(
                    "OpenAI account has no credits remaining. Add credits at "
                    "https://platform.openai.com/settings/organization/billing/ "
                    "or configure a different provider.",
                    kind="auth",
                    detail=body[:300],
                )
            return LLMError("Rate limit reached.", kind="rate_limit", detail=str(exc))
        if isinstance(exc, APITimeoutError):
            return LLMError("Request timed out.", kind="timeout", detail=str(exc))
        if isinstance(exc, APIConnectionError):
            return LLMError(
                "Could not reach the AI provider. Check internet connectivity.",
                kind="network",
                detail=str(exc),
            )
        if isinstance(exc, BadRequestError):
            code = exc.code if hasattr(exc, "code") else "bad_request"
            return LLMError(
                f"The AI provider rejected the request ({code}).",
                kind="invalid_params",
                detail=str(exc),
            )
        if isinstance(exc, APIStatusError):
            retryable = exc.status_code >= 500
            return LLMError(
                f"Provider server error HTTP {exc.status_code}.",
                kind="api" if retryable else "internal",
                detail=str(exc),
            )
        return LLMError(f"Unexpected LLM error: {exc}", kind="internal")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        model = self.settings.embedding_model
        if self.settings.provider == "gemini" and model.startswith("text-embedding-3"):
            model = "text-embedding-004"
        try:
            response = await self.client.embeddings.create(model=model, input=texts)
        except AuthenticationError as exc:
            raise LLMError("OpenAI rejected the API key.", kind="auth", detail=str(exc)) from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise LLMError("Embedding request failed.", kind="network", detail=str(exc)) from exc
        except RateLimitError as exc:
            raise LLMError("Embedding rate limit.", kind="rate_limit", detail=str(exc)) from exc
        return [item.embedding for item in response.data]
