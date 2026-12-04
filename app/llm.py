from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import (
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_CHAT_MODEL,
    OPENAI_EMBEDDING_MODEL,
)


def get_chat_model() -> BaseChatModel:
    if LLM_PROVIDER == "ollama":
        return ChatOllama(
            model=OLLAMA_CHAT_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
    if LLM_PROVIDER == "openai":
        return ChatOpenAI(
            model=OPENAI_CHAT_MODEL,
            base_url=OPENAI_BASE_URL,
            api_key=OPENAI_API_KEY,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER {LLM_PROVIDER!r}; use 'ollama' or 'openai'."
    )


def get_embedding_model() -> Embeddings:
    if LLM_PROVIDER == "ollama":
        return OllamaEmbeddings(
            model=OLLAMA_EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
    if LLM_PROVIDER == "openai":
        return OpenAIEmbeddings(
            model=OPENAI_EMBEDDING_MODEL,
            base_url=OPENAI_BASE_URL,
            api_key=OPENAI_API_KEY,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER {LLM_PROVIDER!r}; use 'ollama' or 'openai'."
    )
