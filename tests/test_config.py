import pytest

from research_analyst.config import Settings


def test_openai_embedding_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_BACKEND", "openai")
    monkeypatch.setenv("CHAT_BACKEND", "ollama")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings()


def test_openai_chat_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    monkeypatch.setenv("CHAT_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings()


def test_local_ollama_allows_empty_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    monkeypatch.setenv("CHAT_BACKEND", "ollama")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    s = Settings()
    assert s.embedding_backend == "local"
    assert s.chat_backend == "ollama"
