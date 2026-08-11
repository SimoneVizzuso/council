import pytest

from src.config import Settings


def test_default_values() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.ollama_remote_url == "http://localhost:11434/v1"
    assert settings.ollama_local_url == "http://localhost:11435/v1"
    assert settings.model_agent_a == "qwen3.6:35b"
    assert settings.model_agent_b == "gemma4:31b"
    assert settings.model_slm == "qwen3.5:9b"
    assert settings.score_threshold == 8
    assert settings.max_iterations == 5
    assert settings.request_timeout == 120
    assert settings.judge_max_tokens is None
    assert settings.judge_num_ctx == 16384


def test_overrides_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCORE_THRESHOLD", "9")
    monkeypatch.setenv("MAX_ITERATIONS", "3")
    monkeypatch.setenv("MODEL_AGENT_A", "custom-model")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.score_threshold == 9
    assert settings.max_iterations == 3
    assert settings.model_agent_a == "custom-model"
