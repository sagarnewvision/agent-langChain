from app.config import (
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_CHAT_MODEL,
    OPENAI_EMBEDDING_MODEL,
)
from app.llm import get_chat_model, get_embedding_model


def main() -> None:
    if LLM_PROVIDER != "openai":
        raise SystemExit("Set LLM_PROVIDER=openai in .env to run this check.")
    if not OPENAI_API_KEY:
        raise SystemExit("Set OPENAI_API_KEY in .env before running this check.")
    

    print(f"Testing chat deployment: {OPENAI_CHAT_MODEL}")
    response = get_chat_model().invoke("Reply with: chat connection works")
    if not response.content:
        raise RuntimeError("Chat request succeeded but returned an empty response.")
    print("Chat connection: OK")

    print(f"Testing embedding deployment: {OPENAI_EMBEDDING_MODEL}")
    embedding = get_embedding_model().embed_query("Test embedding connection")
    if not embedding:
        raise RuntimeError("Embedding request succeeded but returned an empty vector.")
    print(f"Embedding connection: OK ({len(embedding)} dimensions)")


if __name__ == "__main__":
    main()
