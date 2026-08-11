import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict):
    topic: str
    search_data: str
    proposal_a: str
    proposal_b: str
    unified_proposal: str
    critique: str
    score: int
    iterations: int
    feedback: str
    history: Annotated[list[dict[str, Any]], operator.add]
    node_metrics: Annotated[list[dict[str, Any]], operator.add]
