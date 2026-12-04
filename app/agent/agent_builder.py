import logging
from functools import lru_cache

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.prompts import SYSTEM_PROMPT
from app.llm import get_chat_model
from app.tools.knowledge_tool import knowledge_search
from app.tools.wikipedia_tool import wikipedia_search
from app.tools.weather_tool import weather_search

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_agent():
    """Create one shared agent with an in-memory checkpointer."""
    model = get_chat_model()
    tools = [knowledge_search, wikipedia_search, weather_search]
    checkpointer = InMemorySaver()

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )


def run_agent(question: str, session_id: str = "default") -> dict:
    """Run agent and return answer plus a simplified execution trace."""
    agent = get_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": session_id}},
    )

    messages = result.get("messages", [])
    tool_calls = []
    tool_results = []

    for message in messages:
        for call in getattr(message, "tool_calls", []) or []:
            tool_calls.append({
                "name": call.get("name"),
                "args": call.get("args", {}),
            })

        if getattr(message, "type", "") == "tool":
            tool_results.append({
                "name": getattr(message, "name", None),
                "content": str(getattr(message, "content", "")),
            })

    final_answer = ""
    for message in reversed(messages):
        if getattr(message, "type", "") != "ai":
            continue

        content = getattr(message, "content", "")
        if isinstance(content, str):
            final_answer = content
        elif isinstance(content, list):
            final_answer = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        if final_answer:
            break

    return {
        "session_id": session_id,
        "question": question,
        "answer": final_answer,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
    }
