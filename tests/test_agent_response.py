from types import SimpleNamespace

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
    assert ChatResponse.model_validate(result).answer == "API test successful."
