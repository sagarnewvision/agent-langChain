import pytest
from app.config import RUN_LLM_TESTS
from app.agent.agent_builder import run_agent

pytestmark = pytest.mark.skipif(
    not RUN_LLM_TESTS,
    reason="Set RUN_LLM_TESTS=true to run tests requiring the configured provider and an ingested DB.",
)


def test_agent_returns_answer():
    result = run_agent(
        "What does the company handbook say?",
        session_id="pytest-agent-session",
    )
    assert result["answer"]
    assert result["question"]
