import io
from typing import Any

import pytest
from rich.console import Console

from main import build_initial_state, run_council
from src.config import settings
from src.graph import build_graph
from src.state import AgentState


def _fake_graph() -> Any:
    def fake_search(state: AgentState) -> dict[str, Any]:
        return {"search_data": "dati finti"}

    def fake_strategist_a(state: AgentState) -> dict[str, Any]:
        return {"proposal_a": "proposta A"}

    def fake_strategist_b(state: AgentState) -> dict[str, Any]:
        return {"proposal_b": "proposta B"}

    def fake_synthesizer(state: AgentState) -> dict[str, Any]:
        return {"unified_proposal": "idea fusa", "critique": "rischio principale"}

    def fake_judge(state: AgentState) -> dict[str, Any]:
        return {
            "score": 9,
            "feedback": "",
            "iterations": state["iterations"] + 1,
            "history": [{"iteration": state["iterations"] + 1, "score": 9}],
        }

    def fake_finalize(state: AgentState) -> dict[str, Any]:
        return {}

    return build_graph(
        search_fn=fake_search,
        strategist_a_fn=fake_strategist_a,
        strategist_b_fn=fake_strategist_b,
        synthesizer_fn=fake_synthesizer,
        judge_fn=fake_judge,
        finalize_fn=fake_finalize,
    )


def test_build_initial_state_sets_topic_and_defaults() -> None:
    state = build_initial_state("AI note-taking apps")

    assert state["topic"] == "AI note-taking apps"
    assert state["score"] == 0
    assert state["iterations"] == 0
    assert state["history"] == []


def test_run_council_streams_and_returns_final_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "score_threshold", 8)
    monkeypatch.setattr(settings, "max_iterations", 5)
    silent_console = Console(file=io.StringIO(), no_color=True, width=100)

    final_state = run_council(
        "AI note-taking apps", graph=_fake_graph(), console=silent_console
    )

    assert final_state["unified_proposal"] == "idea fusa"
    assert final_state["score"] == 9
    assert final_state["iterations"] == 1
