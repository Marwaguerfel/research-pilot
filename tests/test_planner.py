from unittest.mock import MagicMock, patch


@patch("agent.planner.anthropic.Anthropic")
def test_decompose_returns_list(mock_cls):
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    mock_client.messages.create.return_value.content = [
        MagicMock(text='["Q1", "Q2", "Q3"]')
    ]
    from agent.planner import QuestionPlanner
    result = QuestionPlanner().decompose("anything")
    assert result == ["Q1", "Q2", "Q3"]


@patch("agent.planner.anthropic.Anthropic")
def test_decompose_fallback_on_bad_json(mock_cls):
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    mock_client.messages.create.return_value.content = [
        MagicMock(text="I cannot do that")
    ]
    from agent.planner import QuestionPlanner
    result = QuestionPlanner().decompose("my question")
    assert result == ["my question"]


@patch("agent.planner.anthropic.Anthropic")
def test_decompose_fallback_on_wrong_count(mock_cls):
    mock_client = MagicMock()
    mock_cls.return_value = mock_client
    # Only 2 items — fails validation (min 3)
    mock_client.messages.create.return_value.content = [
        MagicMock(text='["Q1", "Q2"]')
    ]
    from agent.planner import QuestionPlanner
    result = QuestionPlanner().decompose("my question")
    assert result == ["my question"]
