from __future__ import annotations

from smolagents import InferenceClientModel, LiteLLMModel, Model

from app.config import Settings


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
        return LiteLLMModel(
            model_id=settings.llm_model,
            api_key=_resolve_litellm_api_key(settings),
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
