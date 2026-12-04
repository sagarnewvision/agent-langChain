from app.config import RETRIEVAL_K
from app.rag.vector_store import get_vector_store


def retrieve_documents(query: str, k: int = RETRIEVAL_K):
    """Return relevant LangChain Documents for a user query."""
    return get_vector_store().similarity_search(query, k=k)


def retrieve_with_scores(query: str, k: int = RETRIEVAL_K):
    """Return relevant documents with Chroma distance scores."""
    return get_vector_store().similarity_search_with_score(query, k=k)
