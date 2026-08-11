from typing import Any, Protocol

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agents.nodes import (
    search_node,
    slm_judge_node,
    strategist_a_node,
    strategist_b_node,
    synthesizer_skeptic_node,
)
from src.config import settings
from src.state import AgentState
from src.storage.db import get_connection, save_session
from src.storage.exporter import export_report


class NodeFn(Protocol):
    def __call__(self, state: AgentState) -> dict[str, Any]: ...


def finalize_node(state: AgentState) -> dict[str, Any]:
    conn = get_connection()
    try:
        save_session(conn, state)
    finally:
        conn.close()
    export_report(state)
    return {}


def route_after_judge(state: AgentState) -> str:
    if (
        state["score"] >= settings.score_threshold
        or state["iterations"] >= settings.max_iterations
    ):
        return "finalize"
    return "continue"


def build_graph(
    search_fn: NodeFn = search_node,
    strategist_a_fn: NodeFn = strategist_a_node,
    strategist_b_fn: NodeFn = strategist_b_node,
    synthesizer_fn: NodeFn = synthesizer_skeptic_node,
    judge_fn: NodeFn = slm_judge_node,
    finalize_fn: NodeFn = finalize_node,
) -> CompiledStateGraph[AgentState, Any, AgentState, AgentState]:
    graph = StateGraph(AgentState)

    graph.add_node("search", search_fn)
    graph.add_node("strategist_a", strategist_a_fn)
    graph.add_node("strategist_b", strategist_b_fn)
    graph.add_node("synthesizer_skeptic", synthesizer_fn)
    graph.add_node("slm_judge", judge_fn)
    graph.add_node("finalize", finalize_fn)

    graph.add_edge(START, "search")
    graph.add_edge("search", "strategist_a")
    graph.add_edge("strategist_a", "strategist_b")
    graph.add_edge("strategist_b", "synthesizer_skeptic")
    graph.add_edge("synthesizer_skeptic", "slm_judge")
    graph.add_conditional_edges(
        "slm_judge",
        route_after_judge,
        {"continue": "strategist_a", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile()
