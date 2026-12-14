import logging
from functools import lru_cache
import json

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry import trace

from app.agent.prompts import SYSTEM_PROMPT
from app.llm import get_chat_model
from app.tools.knowledge_tool import knowledge_search
from app.tools.wikipedia_tool import wikipedia_search
from app.tools.weather_tool import weather_search
from app.config import (
    LLM_PROVIDER,
    OLLAMA_CHAT_MODEL,
    OPENAI_CHAT_MODEL,
)
from app.telemetry import (
    attribute_json,
    extract_plan,
    get_tracer,
    text_content,
)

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
    tracer = get_tracer("app.agent")
    model_name = (
        OLLAMA_CHAT_MODEL if LLM_PROVIDER == "ollama" else OPENAI_CHAT_MODEL
    )

    with tracer.start_as_current_span("agent.invoke") as span:
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        span.set_attribute("gen_ai.provider.name", LLM_PROVIDER)
        span.set_attribute("gen_ai.request.model", model_name)
        span.set_attribute("gen_ai.conversation.id", session_id)
        span.set_attribute("gen_ai.input.messages", attribute_json([
            {"role": "user", "content": question}
        ]))

        try:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config={"configurable": {"thread_id": session_id}},
            )
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
            raise

        messages = result.get("messages", [])
        tool_calls = []
        tool_results = []
        retrieved_context = []
        plan = extract_plan(messages)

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

        for item in tool_results:
            if item.get("name") == "knowledge_search":
                try:
                    parsed = json.loads(item["content"])
                    if isinstance(parsed, list):
                        retrieved_context.extend(parsed)
                except (json.JSONDecodeError, TypeError):
                    pass

        span.set_attribute("agent.plan", attribute_json(plan))
        span.set_attribute("agent.message_count", len(messages))
        span.set_attribute("agent.tool_calls", attribute_json(tool_calls))
        span.set_attribute("agent.tool_results", attribute_json(tool_results))
        span.set_attribute("agent.retrieved_context", attribute_json(retrieved_context))
        span.set_attribute("gen_ai.output.messages", attribute_json([
            {"role": "assistant", "content": final_answer}
        ]))
        span.set_attribute("gen_ai.response.text", text_content(final_answer))

        span_context = span.get_span_context()
        trace_id = format(span_context.trace_id, "032x")
        span_id = format(span_context.span_id, "016x")

        return {
            "session_id": session_id,
            "question": question,
            "answer": final_answer,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "plan": plan,
            "retrieved_context": retrieved_context,
            "trace_id": trace_id,
            "span_id": span_id,
        }
