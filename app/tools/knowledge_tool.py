import json
from typing import Annotated

from langchain.tools import tool
from pydantic import Field

from app.config import RETRIEVAL_K
from app.rag.retriever import retrieve_with_scores
from app.telemetry import attribute_json, get_tracer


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
        tracer = get_tracer("app.retrieval")
        with tracer.start_as_current_span("rag.retrieve") as span:
            span.set_attribute("retrieval.system", "chroma")
            span.set_attribute("retrieval.query.text", query)
            span.set_attribute("retrieval.requested_count", top_k)
            matches = retrieve_with_scores(query, k=top_k)
            span.set_attribute("retrieval.result_count", len(matches))
            if not matches:
                span.set_attribute("retrieval.documents", "[]")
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
            span.set_attribute("retrieval.documents", attribute_json(results))
            return json.dumps(results, ensure_ascii=False)
    except Exception as exc:
        return f"Knowledge search failed: {type(exc).__name__}: {exc}"
