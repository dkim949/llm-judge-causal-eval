import pytest

from llm_judge_causal_eval.judge import MockJudge, RealAPIJudge


def test_mock_prefers_length_and_then_a_header():
    by_length = MockJudge(
        length_weight=1.0, header_weight=0.0, list_weight=0.0, bold_weight=0.0
    )
    assert by_length.vote("q", "short", "short " + "word " * 40) == "B"

    by_header = MockJudge(
        length_weight=0.0, header_weight=1.0, list_weight=0.0, bold_weight=0.0
    )
    styled = "# Title\n\nA plain sentence."
    assert by_header.vote("q", "A plain sentence.", styled) == "B"
    assert by_header.vote("q", "same", "same") == "tie"
    assert by_header.vote("q", "same", "same") == "tie"


def test_real_api_judge_refuses_without_a_network_call():
    with pytest.raises(NotImplementedError):
        RealAPIJudge().vote("q", "a", "b")
