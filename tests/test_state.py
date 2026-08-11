import operator
from typing import get_type_hints

from src.state import AgentState


def test_agent_state_has_expected_keys() -> None:
    hints = get_type_hints(AgentState, include_extras=True)

    assert set(hints.keys()) == {
        "topic",
        "search_data",
        "proposal_a",
        "proposal_b",
        "unified_proposal",
        "critique",
        "score",
        "iterations",
        "feedback",
        "history",
        "node_metrics",
    }


def test_history_accumulates_via_operator_add() -> None:
    hints = get_type_hints(AgentState, include_extras=True)
    history_hint = hints["history"]

    assert history_hint.__metadata__[0] is operator.add


def test_node_metrics_accumulates_via_operator_add() -> None:
    hints = get_type_hints(AgentState, include_extras=True)
    node_metrics_hint = hints["node_metrics"]

    assert node_metrics_hint.__metadata__[0] is operator.add


def test_agent_state_instance_shape() -> None:
    state: AgentState = {
        "topic": "AI note-taking apps",
        "search_data": "raw search results",
        "proposal_a": "structured proposal",
        "proposal_b": "creative proposal",
        "unified_proposal": "merged proposal",
        "critique": "risks and gaps",
        "score": 7,
        "iterations": 1,
        "feedback": "sharpen the pricing model",
        "history": [{"iteration": 1, "score": 7}],
        "node_metrics": [{"node": "search", "duration_seconds": 1.2}],
    }

    assert state["topic"] == "AI note-taking apps"
    assert state["history"][0]["score"] == 7
