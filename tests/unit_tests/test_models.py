import pytest

from agents.utils import models


@pytest.fixture(autouse=True)
def _clear_model_env(monkeypatch):
    for option in models.MODEL_OPTIONS:
        monkeypatch.delenv(option.model_env, raising=False)
        monkeypatch.delenv(option.api_key_env, raising=False)
        if option.base_url_env:
            monkeypatch.delenv(option.base_url_env, raising=False)
    monkeypatch.delenv("DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("MODEL_MAX_TOKENS", raising=False)


def test_model_options_include_requested_providers() -> None:
    keys = [option.key for option in models.model_options()]
    assert keys == ["gemini", "claude", "nvidia", "deepseek", "groq"]


def test_model_ids_support_provider_prefixes_and_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_MODEL", '"anthropic:claude-opus-5.5"')
    monkeypatch.setenv("NVIDIA_MODEL", "")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4.1-1214")

    assert models.model_id_for("claude") == "claude-opus-5.5"
    assert models.model_id_for("nvidia") == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert models.model_id_for("deepseek") == "deepseek-v4.1-1214"


def test_model_availability_and_default_selection(monkeypatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "your_key_here")
    assert not models.model_is_configured("nvidia")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert models.model_is_configured("claude")
    assert models.default_model_key() == "claude"

    monkeypatch.setenv("DEFAULT_MODEL", "nvidia")
    assert models.default_model_key() == "nvidia"


def test_resolve_model_key_accepts_aliases_and_falls_back(monkeypatch) -> None:
    monkeypatch.setenv("DEFAULT_MODEL", "nvidia")

    assert models.resolve_model_key("anthropic") == "claude"
    assert models.resolve_model_key("google") == "gemini"
    assert models.resolve_model_key("unknown-model") == "nvidia"


def test_build_chat_model_constructs_each_provider(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvidia-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4.1-1214")
    monkeypatch.setenv("MODEL_MAX_TOKENS", "1024")

    gemini = models.build_chat_model("gemini")
    claude = models.build_chat_model("claude")
    nvidia = models.build_chat_model("nvidia")
    deepseek = models.build_chat_model("deepseek")
    groq = models.build_chat_model("groq")

    assert type(gemini).__name__ == "ChatGoogleGenerativeAI"
    assert gemini.max_output_tokens == 1024
    assert type(claude).__name__ == "ChatAnthropic"
    assert claude.model == "claude-opus-5.5"
    assert claude.max_tokens == 1024

    assert type(nvidia).__name__ == "ChatOpenAI"
    assert nvidia.model_name == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert nvidia.openai_api_base == "https://integrate.api.nvidia.com/v1"
    assert nvidia.stream_usage is False

    assert type(deepseek).__name__ == "ChatOpenAI"
    assert deepseek.model_name == "deepseek-v4.1-1214"
    assert deepseek.openai_api_base == "https://api.deepseek.com/v1"

    assert type(groq).__name__ == "ChatGroq"
    assert groq.max_tokens == 1024


def test_build_chat_model_accepts_custom_openai_compatible_base_url(monkeypatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvidia-key")
    monkeypatch.setenv("NVIDIA_BASE_URL", "https://nim.example.test/v1")
    monkeypatch.setenv("NVIDIA_MODEL", "nvidia/custom-model")

    nvidia = models.build_chat_model("nvidia")

    assert nvidia.openai_api_base == "https://nim.example.test/v1"
    assert nvidia.model_name == "nvidia/custom-model"


def test_build_chat_model_missing_key_raises_helpful_error() -> None:
    with pytest.raises(models.ModelConfigError, match="NVIDIA_API_KEY"):
        models.build_chat_model("nvidia")


def test_graph_get_agent_uses_and_caches_selected_model(monkeypatch) -> None:
    import agents.graph as graph_module

    built: list[str] = []

    def fake_build_chat_model(key: str):
        built.append(key)
        return f"model:{key}"

    monkeypatch.setattr(graph_module, "build_chat_model", fake_build_chat_model)
    monkeypatch.setattr(
        graph_module,
        "create_agent",
        lambda **kwargs: {"model": kwargs["model"], "name": kwargs["name"]},
    )
    monkeypatch.setattr(graph_module, "_AGENT_CACHE", {})

    first = graph_module.get_agent("claude")
    second = graph_module.get_agent("claude")

    assert built == ["claude"]
    assert first is second
    assert first == {"model": "model:claude", "name": "Your AI Bestfriend"}


def test_graph_get_agent_cache_rebuilds_when_model_id_changes(monkeypatch) -> None:
    import agents.graph as graph_module

    built: list[str] = []

    def fake_build_chat_model(key: str):
        built.append(key)
        return f"model:{key}:{models.model_id_for(key)}"

    monkeypatch.setattr(graph_module, "build_chat_model", fake_build_chat_model)
    monkeypatch.setattr(
        graph_module,
        "create_agent",
        lambda **kwargs: {"model": kwargs["model"], "name": kwargs["name"]},
    )
    monkeypatch.setattr(graph_module, "_AGENT_CACHE", {})
    monkeypatch.setenv("NVIDIA_API_KEY", "nvidia-key")
    monkeypatch.setenv("NVIDIA_MODEL", "nvidia/model-a")

    first = graph_module.get_agent("nvidia")
    same = graph_module.get_agent("nvidia")
    monkeypatch.setenv("NVIDIA_MODEL", "nvidia/model-b")
    rebuilt = graph_module.get_agent("nvidia")

    assert built == ["nvidia", "nvidia"]
    assert first is same
    assert rebuilt is not first
    assert rebuilt["model"].endswith("nvidia/model-b")
