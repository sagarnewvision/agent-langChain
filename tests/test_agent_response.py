from types import SimpleNamespace
import json

from app.agent import agent_builder
from app.api.schemas import ChatResponse


def test_run_agent_extracts_text_from_content_blocks(monkeypatch):
    class FakeAgent:
        def invoke(self, *_args, **_kwargs):
            return {
                "messages": [
                    SimpleNamespace(
                        type="ai",
                        content=[
                            {
                                "type": "text",
                                "text": "API test successful.",
                                "phase": "final_answer",
                            }
                        ],
                        tool_calls=[],
                    )
                ]
            }

    monkeypatch.setattr(agent_builder, "get_agent", lambda: FakeAgent())

    result = agent_builder.run_agent("test", session_id="test-session")

    assert result["answer"] == "API test successful."
    assert result["plan"] == [
        {
            "step": 1,
            "content": "API test successful.",
            "tool_calls": [],
        }
    ]
    assert result["retrieved_context"] == []
    assert result["trace_id"]
    assert result["span_id"]
    assert ChatResponse.model_validate(result).answer == "API test successful."


def test_run_agent_exposes_retrieval_plan_and_trace_details(monkeypatch):
    retrieved = [
        {
            "content": "Annual leave is 20 days.",
            "source": "leave_policy.pdf",
            "page": 3,
            "chunk_id": 2,
            "distance": 0.12,
        }
    ]

    class FakeAgent:
        def invoke(self, *_args, **_kwargs):
            return {
                "messages": [
                    SimpleNamespace(
                        type="ai",
                        content="",
                        tool_calls=[
                            {
                                "name": "knowledge_search",
                                "args": {"query": "annual leave", "top_k": 4},
                            }
                        ],
                    ),
                    SimpleNamespace(
                        type="tool",
                        name="knowledge_search",
                        content=json.dumps(retrieved),
                    ),
                    SimpleNamespace(
                        type="ai",
                        content="Annual leave is 20 days.",
                        tool_calls=[],
                    ),
                ]
            }

    monkeypatch.setattr(agent_builder, "get_agent", lambda: FakeAgent())

    result = agent_builder.run_agent(
        "How much annual leave?",
        session_id="retrieval-session",
    )

    assert result["answer"] == "Annual leave is 20 days."
    assert result["tool_calls"] == [
        {
            "name": "knowledge_search",
            "args": {"query": "annual leave", "top_k": 4},
        }
    ]
    assert result["tool_results"][0]["name"] == "knowledge_search"
    assert result["retrieved_context"] == retrieved
    assert result["plan"][0]["tool_calls"][0]["name"] == "knowledge_search"
    assert result["trace_id"]
    assert result["span_id"]

    response = ChatResponse.model_validate(result)
    assert response.retrieved_context == retrieved
    assert response.plan == result["plan"]
