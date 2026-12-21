from __future__ import annotations

import time
from typing import Any

from smolagents import InferenceClientModel, LiteLLMModel, Model

from app.config import Settings

_GEMINI_FALLBACK_CHAIN: dict[str, list[str]] = {
    "gemini/gemini-2.5-pro": ["gemini/gemini-2.5-flash", "gemini/gemini-2.5-flash-lite"],
    "gemini/gemini-2.5-flash": ["gemini/gemini-2.5-flash-lite"],
}


def _is_transient_unavailable_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "serviceunavailable" in name
        or "unavailable" in msg
        or "503" in msg
        or "high demand" in msg
        or "overloaded" in msg
    )


class ResilientLiteLLMModel(LiteLLMModel):
    """LiteLLMModel with short backoff retries and Gemini fallback on transient 503s."""

    def generate(
        self,
        messages: list[Any],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Any] | None = None,
        **kwargs,
    ):
        original_model_id = self.model_id
        attempts: list[tuple[str, float]] = [(original_model_id, 0.0), (original_model_id, 1.5)]
        for fallback_id in _GEMINI_FALLBACK_CHAIN.get(original_model_id, []):
            attempts.append((fallback_id, 0.5))

        last_exc: Exception | None = None
        try:
            for candidate_model, delay_seconds in attempts:
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
                self.model_id = candidate_model
                try:
                    return super().generate(
                        messages=messages,
                        stop_sequences=stop_sequences,
                        response_format=response_format,
                        tools_to_call_from=tools_to_call_from,
                        **kwargs,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if not _is_transient_unavailable_error(exc):
                        raise
            assert last_exc is not None
            raise last_exc
        finally:
            self.model_id = original_model_id


def _resolve_litellm_api_key(settings: Settings) -> str | None:
    model_lower = settings.llm_model.lower()
    if model_lower.startswith("gemini/"):
        return settings.gemini_api_key
    if model_lower.startswith("groq/"):
        return settings.groq_api_key
    if model_lower.startswith(("openai/", "gpt-")):
        return settings.openai_api_key
    return settings.openai_api_key or settings.gemini_api_key or settings.groq_api_key


def is_model_configured(settings: Settings) -> bool:
    """Return True if credentials exist for the configured LLM provider."""
    if settings.llm_provider == "huggingface":
        return bool(settings.hf_token and settings.hf_token.strip())
    if settings.llm_provider == "litellm":
        key = _resolve_litellm_api_key(settings)
        return bool(key and key.strip())
    return False


def build_model(settings: Settings) -> Model:
    """Construct the smolagents Model instance from settings."""
    if settings.llm_provider == "huggingface":
        return InferenceClientModel(
            model_id=settings.llm_model,
            token=settings.hf_token,
        )
    if settings.llm_provider == "litellm":
        return ResilientLiteLLMModel(
            model_id=settings.llm_model,
            api_key=_resolve_litellm_api_key(settings),
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
