from typing import Annotated

import requests
from pydantic import Field
from langchain.tools import tool

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"


@tool
def wikipedia_search(
    query: str,
    result_count: Annotated[
        int, Field(ge=1, le=10, description="Number of results to return, from 1 to 10.")
    ] = 3,
) -> str:
    """Search Wikipedia for general information and choose how many results to return."""
    try:
        response = requests.get(
            WIKIPEDIA_API,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": result_count,
            },
            headers={"User-Agent": "AgentEvaluationDemo/1.0"},
            timeout=15,
        )
        response.raise_for_status()
        items = response.json().get("query", {}).get("search", [])
        if not items:
            return "No Wikipedia results found."
        return "\n\n".join(
            f"Title: {item['title']}\nSnippet: {item['snippet']}"
            for item in items
        )
    except requests.RequestException as exc:
        return f"Wikipedia API request failed: {exc}"
