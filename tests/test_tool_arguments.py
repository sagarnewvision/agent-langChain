import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.tools import knowledge_tool, weather_tool, wikipedia_tool


def test_weather_tool_accepts_temperature_unit(monkeypatch):
    responses = [
        SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "results": [
                    {"name": "London", "country": "UK", "latitude": 51.5, "longitude": -0.1}
                ]
            },
        ),
        SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "current": {
                    "temperature_2m": 68,
                    "apparent_temperature": 67,
                    "relative_humidity_2m": 50,
                    "weather_code": 0,
                }
            },
        ),
    ]
    calls = []

    def fake_get(*args, **kwargs):
        calls.append((args, kwargs))
        return responses.pop(0)

    monkeypatch.setattr(weather_tool.requests, "get", fake_get)

    result = weather_tool.weather_search.invoke(
        {"city": "London", "temperature_unit": "fahrenheit"}
    )

    assert "Temperature: 68 °F" in result
    assert calls[1][1]["params"]["temperature_unit"] == "fahrenheit"


def test_wikipedia_tool_passes_result_count(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"query": {"search": []}}

    def fake_get(_url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr(wikipedia_tool.requests, "get", fake_get)

    wikipedia_tool.wikipedia_search.invoke(
        {"query": "LangChain", "result_count": 5}
    )

    assert captured["params"]["srlimit"] == 5


def test_knowledge_tool_passes_retrieval_count(monkeypatch):
    captured = {}

    def fake_retrieve(query, k):
        captured.update(query=query, k=k)
        return [
            (
                SimpleNamespace(
                    page_content="Annual leave policy.",
                    metadata={"source": "handbook.pdf", "page": 2},
                ),
                0.1,
            )
        ]

    monkeypatch.setattr(knowledge_tool, "retrieve_with_scores", fake_retrieve)

    result = knowledge_tool.knowledge_search.invoke(
        {"query": "annual leave", "top_k": 7}
    )

    assert captured == {"query": "annual leave", "k": 7}
    assert json.loads(result)[0]["source"] == "handbook.pdf"


def test_tool_argument_counts_are_bounded():
    with pytest.raises(ValidationError):
        wikipedia_tool.wikipedia_search.args_schema.model_validate(
            {"query": "test", "result_count": 11}
        )

    with pytest.raises(ValidationError):
        knowledge_tool.knowledge_search.args_schema.model_validate(
            {"query": "test", "top_k": 0}
        )
