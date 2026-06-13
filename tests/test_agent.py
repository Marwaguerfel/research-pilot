import pytest
from unittest.mock import patch, MagicMock
from agent.state import ResearchState, initial_state


def test_state_init():
    state = initial_state("What is RAG?")
    assert state["question"] == "What is RAG?"
    assert state["search_results"] == []
    assert state["summaries"] == []
    assert state["final_report"] == ""
    assert state["messages"] == []
    assert state["iteration"] == 0


def test_state_has_required_keys():
    state = initial_state("test")
    required = {"question", "search_results", "summaries", "final_report", "messages", "iteration"}
    assert required.issubset(state.keys())


@patch("agent.tools.TavilyClient")
def test_web_search(mock_tavily_cls):
    mock_client = MagicMock()
    mock_tavily_cls.return_value = mock_client
    mock_client.search.return_value = {
        "results": [
            {"title": "Test Title", "content": "Test snippet", "url": "https://example.com"}
        ]
    }
    from agent.tools import web_search
    result = web_search("diffusion models")
    assert isinstance(result, str)
    assert len(result) > 0
    assert "example.com" in result


@patch("anthropic.Anthropic")
def test_summarize(mock_anthropic_cls):
    mock_client = MagicMock()
    mock_anthropic_cls.return_value = mock_client
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text="This is a short summary.")]
    mock_client.messages.create.return_value = mock_message

    from agent.tools import summarize_text
    result = summarize_text("Long article text here...", "What is RAG?")
    assert isinstance(result, str)
    assert len(result) < 500


@pytest.mark.integration
def test_agent_runs():
    from agent.core import app
    from agent.state import initial_state

    state = initial_state("What is RAG?")
    result = app.invoke(state)
    assert result["final_report"] != ""
    assert isinstance(result["final_report"], str)
