from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import CHROMA_COLLECTION, CHROMA_PERSIST_DIR
from app.llm import get_embedding_model


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    return get_embedding_model()


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        persist_directory=str(CHROMA_PERSIST_DIR),
        embedding_function=get_embeddings(),
    )
