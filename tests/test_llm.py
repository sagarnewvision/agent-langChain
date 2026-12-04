import pytest

from app import llm


def test_openai_chat_model_uses_configured_deployment(monkeypatch):
    expected = {
        "model": "gpt-6-luna",
        "base_url": "https://example.openai.azure.com/openai/v1",
        "api_key": "test-key",
    }
    monkeypatch.setattr(llm, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(llm, "OPENAI_CHAT_MODEL", expected["model"])
    monkeypatch.setattr(llm, "OPENAI_BASE_URL", expected["base_url"])
    monkeypatch.setattr(llm, "OPENAI_API_KEY", expected["api_key"])
    monkeypatch.setattr(llm, "ChatOpenAI", lambda **kwargs: kwargs)

    assert llm.get_chat_model() == expected


def test_openai_embeddings_use_configured_model(monkeypatch):
    expected = {
        "model": "text-embedding-3-large",
        "base_url": "https://example.openai.azure.com/openai/v1",
        "api_key": "test-key",
    }
    monkeypatch.setattr(llm, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(llm, "OPENAI_EMBEDDING_MODEL", expected["model"])
    monkeypatch.setattr(llm, "OPENAI_BASE_URL", expected["base_url"])
    monkeypatch.setattr(llm, "OPENAI_API_KEY", expected["api_key"])
    monkeypatch.setattr(llm, "OpenAIEmbeddings", lambda **kwargs: kwargs)

    assert llm.get_embedding_model() == expected


@pytest.mark.parametrize("factory", [llm.get_chat_model, llm.get_embedding_model])
def test_unknown_provider_is_rejected(monkeypatch, factory):
    monkeypatch.setattr(llm, "LLM_PROVIDER", "unsupported")

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        factory()
