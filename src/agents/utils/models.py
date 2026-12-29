from __future__ import annotations

import os
from dataclasses import dataclass


class ModelConfigError(RuntimeError):
    """Raised when the selected model is missing required configuration."""


@dataclass(frozen=True)
class ModelOption:
    key: str
    label: str
    provider: str
    model_env: str
    default_model: str
    api_key_env: str
    base_url_env: str | None = None
    default_base_url: str | None = None
    strip_prefixes: tuple[str, ...] = ()


MODEL_OPTIONS: tuple[ModelOption, ...] = (
    ModelOption(
        key="gemini",
        label="Gemini",
        provider="google",
        model_env="GOOGLE_MODEL",
        default_model="google_genai:gemini-2.5-flash-lite",
        api_key_env="GOOGLE_API_KEY",
        strip_prefixes=("google_genai", "google"),
    ),
    ModelOption(
        key="claude",
        label="Claude",
        provider="anthropic",
        model_env="CLAUDE_MODEL",
        default_model="anthropic:claude-opus-5.5",
        api_key_env="ANTHROPIC_API_KEY",
        strip_prefixes=("anthropic",),
    ),
    ModelOption(
        key="nvidia",
        label="NVIDIA Nemotron",
        provider="openai",
        model_env="NVIDIA_MODEL",
        default_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        api_key_env="NVIDIA_API_KEY",
        base_url_env="NVIDIA_BASE_URL",
        default_base_url="https://integrate.api.nvidia.com/v1",
    ),
    ModelOption(
        key="deepseek",
        label="DeepSeek",
        provider="openai",
        model_env="DEEPSEEK_MODEL",
        default_model="deepseek-v4.1",
        api_key_env="DEEPSEEK_API_KEY",
        base_url_env="DEEPSEEK_BASE_URL",
        default_base_url="https://api.deepseek.com/v1",
    ),
    ModelOption(
        key="groq",
        label="Groq",
        provider="groq",
        model_env="GROQ_MODEL",
        default_model="llama-3.3-70b-versatile",
        api_key_env="GROQ_API_KEY",
        strip_prefixes=("groq",),
    ),
)

_OPTIONS_BY_KEY = {option.key: option for option in MODEL_OPTIONS}
_MODEL_ALIASES = {
    "google": "gemini",
    "google_genai": "gemini",
    "anthropic": "claude",
    "nvidia_nim": "nvidia",
    "nim": "nvidia",
}
_PLACEHOLDER_VALUES = {"", "xxx", "your_key_here", "your-api-key", "changeme", "none", "null"}
DEFAULT_MAX_TOKENS = 16384


def _env(name: str) -> str:
    value = os.getenv(name) or ""
    return value.strip().strip('"').strip("'").strip()


def normalize_model_key(key: str | None) -> str:
    normalized = str(key or "").strip().lower()
    return _MODEL_ALIASES.get(normalized, normalized)


def get_model_option(key: str) -> ModelOption:
    normalized = normalize_model_key(key)
    option = _OPTIONS_BY_KEY.get(normalized)
    if option is None:
        valid = ", ".join(_OPTIONS_BY_KEY)
        raise ValueError(f"Unknown model '{key}'. Choose one of: {valid}.")
    return option


def model_options() -> tuple[ModelOption, ...]:
    return MODEL_OPTIONS


def model_id_for(key: str | ModelOption) -> str:
    option = key if isinstance(key, ModelOption) else get_model_option(key)
    raw = _env(option.model_env)
    if not raw or raw.lower() in _PLACEHOLDER_VALUES:
        raw = option.default_model
    for prefix in option.strip_prefixes:
        marker = f"{prefix}:"
        if raw.lower().startswith(marker.lower()):
            raw = raw[len(marker) :].strip()
            break
    return raw or option.default_model


def model_is_configured(key: str) -> bool:
    option = get_model_option(key)
    value = _env(option.api_key_env).lower()
    return bool(value) and value not in _PLACEHOLDER_VALUES and not value.startswith(
        "your_"
    )


def model_display_label(key: str) -> str:
    option = get_model_option(key)
    return f"{option.label} · {model_id_for(option)}"


def default_model_key() -> str:
    configured_default = normalize_model_key(_env("DEFAULT_MODEL"))
    if configured_default in _OPTIONS_BY_KEY:
        return configured_default
    for option in MODEL_OPTIONS:
        if model_is_configured(option.key):
            return option.key
    return MODEL_OPTIONS[0].key


def resolve_model_key(key: str | None) -> str:
    normalized = normalize_model_key(key)
    if normalized in _OPTIONS_BY_KEY:
        return normalized
    raw = str(key or "").strip().lower()
    if raw:
        for option in MODEL_OPTIONS:
            if raw == model_id_for(option).lower():
                return option.key
    return default_model_key()


def _max_tokens() -> int:
    raw = _env("MODEL_MAX_TOKENS")
    try:
        value = int(raw) if raw else DEFAULT_MAX_TOKENS
    except ValueError:
        value = DEFAULT_MAX_TOKENS
    return max(256, min(value, 32_768))


def build_chat_model(model_key: str | None = None):
    """Create the LangChain chat model for the selected provider.

    Prompt caching: Gemini, Groq, DeepSeek, and OpenAI-compatible endpoints
    cache repeated prefixes automatically; Anthropic uses an explicit ephemeral
    cache_control breakpoint. graph.py also enables a persistent SQLite
    response cache for every model.
    """
    key = resolve_model_key(model_key)
    option = get_model_option(key)
    if not model_is_configured(key):
        raise ModelConfigError(
            f"{option.label} is selected, but {option.api_key_env} is not set in .env. "
            f"Add {option.api_key_env}=... and restart the app."
        )

    model_name = model_id_for(option)
    api_key = _env(option.api_key_env)
    max_tokens = _max_tokens()

    if option.provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            max_output_tokens=max_tokens,
        )

    if option.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_name,
            api_key=api_key,
            max_tokens=max_tokens,
            model_kwargs={"cache_control": {"type": "ephemeral"}},
        )

    if option.provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model_name,
            api_key=api_key,
            max_tokens=max_tokens,
        )

    if option.provider == "openai":
        from langchain_openai import ChatOpenAI

        base_url = (
            _env(option.base_url_env) if option.base_url_env else ""
        ) or option.default_base_url
        kwargs: dict[str, object] = {
            "model": model_name,
            "api_key": api_key,
            "stream_usage": False,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)

    raise ModelConfigError(f"Unsupported provider '{option.provider}'.")
