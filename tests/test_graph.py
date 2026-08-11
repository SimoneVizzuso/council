from typing import Any

import pytest

from src.config import settings
from src.graph import build_graph, route_after_judge
from src.state import AgentState


def _base_state(**overrides: Any) -> AgentState:
    state: AgentState = {
        "topic": "AI note-taking apps",
        "search_data": "",
        "proposal_a": "",
        "proposal_b": "",
        "unified_proposal": "",
        "critique": "",
        "score": 0,
        "iterations": 0,
        "feedback": "",
        "history": [],
        "node_metrics": [],
    }
    state.update(overrides)  # type: ignore[typeddict-item]
    return state


# --- route_after_judge ------------------------------------------------------


def test_route_continues_when_score_below_threshold_and_iterations_remain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "score_threshold", 8)
    monkeypatch.setattr(settings, "max_iterations", 5)

    assert route_after_judge(_base_state(score=5, iterations=1)) == "continue"


def test_route_finalizes_when_score_meets_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "score_threshold", 8)
    monkeypatch.setattr(settings, "max_iterations", 5)

    assert route_after_judge(_base_state(score=8, iterations=1)) == "finalize"


def test_route_finalizes_when_max_iterations_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "score_threshold", 8)
    monkeypatch.setattr(settings, "max_iterations", 3)

    assert route_after_judge(_base_state(score=3, iterations=3)) == "finalize"


# --- build_graph (dependency-injected fake nodes, no real network) --------


def test_graph_runs_single_cycle_and_finalizes_when_score_high(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "score_threshold", 8)
    monkeypatch.setattr(settings, "max_iterations", 5)

    calls: dict[str, int] = {"search": 0, "strategist_a": 0, "finalize": 0}

    def fake_search(state: AgentState) -> dict[str, Any]:
        calls["search"] += 1
        return {"search_data": "dati finti"}

    def fake_strategist_a(state: AgentState) -> dict[str, Any]:
        calls["strategist_a"] += 1
        return {"proposal_a": "proposta A"}

    def fake_strategist_b(state: AgentState) -> dict[str, Any]:
        return {"proposal_b": "proposta B"}

    def fake_synthesizer(state: AgentState) -> dict[str, Any]:
        return {"unified_proposal": "idea fusa", "critique": "rischio"}

    def fake_judge(state: AgentState) -> dict[str, Any]:
        return {
            "score": 9,
            "feedback": "",
            "iterations": state["iterations"] + 1,
            "history": [{"iteration": state["iterations"] + 1, "score": 9}],
        }

    def fake_finalize(state: AgentState) -> dict[str, Any]:
        calls["finalize"] += 1
        return {}

    graph = build_graph(
        search_fn=fake_search,
        strategist_a_fn=fake_strategist_a,
        strategist_b_fn=fake_strategist_b,
        synthesizer_fn=fake_synthesizer,
        judge_fn=fake_judge,
        finalize_fn=fake_finalize,
    )

    final_state = graph.invoke(_base_state())

    assert final_state["score"] == 9
    assert final_state["iterations"] == 1
    assert calls["search"] == 1
    assert calls["strategist_a"] == 1
    assert calls["finalize"] == 1


def test_graph_loops_back_to_strategist_a_until_score_improves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "score_threshold", 8)
    monkeypatch.setattr(settings, "max_iterations", 5)

    scores = iter([4, 9])
    calls = {"search": 0, "strategist_a": 0, "finalize": 0}

    def fake_search(state: AgentState) -> dict[str, Any]:
        calls["search"] += 1
        return {"search_data": "dati finti"}

    def fake_strategist_a(state: AgentState) -> dict[str, Any]:
        calls["strategist_a"] += 1
        return {"proposal_a": "proposta A"}

    def fake_strategist_b(state: AgentState) -> dict[str, Any]:
        return {"proposal_b": "proposta B"}

    def fake_synthesizer(state: AgentState) -> dict[str, Any]:
        return {"unified_proposal": "idea fusa", "critique": "rischio"}

    def fake_judge(state: AgentState) -> dict[str, Any]:
        score = next(scores)
        return {
            "score": score,
            "feedback": "migliora" if score < 8 else "",
            "iterations": state["iterations"] + 1,
            "history": [{"iteration": state["iterations"] + 1, "score": score}],
        }

    def fake_finalize(state: AgentState) -> dict[str, Any]:
        calls["finalize"] += 1
        return {}

    graph = build_graph(
        search_fn=fake_search,
        strategist_a_fn=fake_strategist_a,
        strategist_b_fn=fake_strategist_b,
        synthesizer_fn=fake_synthesizer,
        judge_fn=fake_judge,
        finalize_fn=fake_finalize,
    )

    final_state = graph.invoke(_base_state())

    assert calls["search"] == 1
    assert calls["strategist_a"] == 2
    assert calls["finalize"] == 1
    assert final_state["score"] == 9
    assert final_state["iterations"] == 2
    assert len(final_state["history"]) == 2
