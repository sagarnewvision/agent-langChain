import json
from typing import Annotated

from langchain.tools import tool
from pydantic import Field

from app.config import RETRIEVAL_K
from app.rag.retriever import retrieve_with_scores


@tool
def knowledge_search(
    query: str,
    top_k: Annotated[
        int, Field(ge=1, le=10, description="Maximum relevant passages to retrieve.")
    ] = RETRIEVAL_K,
) -> str:
    """Search company handbook, employee FAQ and leave policy documents.
    Use this for questions about company policies, employee information,
    benefits, leave, working practices and other internal knowledge.
    Choose top_k between 1 and 10 based on how many passages are useful.
    """
    try:
        matches = retrieve_with_scores(query, k=top_k)
        if not matches:
            return "No relevant company document content was found."

        results = []
        for document, distance in matches:
            results.append({
                "content": document.page_content,
                "source": document.metadata.get("source", "unknown"),
                "page": document.metadata.get("page"),
                "chunk_id": document.metadata.get("chunk_index"),
                "distance": float(distance),
            })
        return json.dumps(results, ensure_ascii=False)
    except Exception as exc:
        return f"Knowledge search failed: {type(exc).__name__}: {exc}"
