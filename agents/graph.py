"""LangGraph state schema and full multi-agent workflow for lung-ct-agents."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class CaseState(TypedDict):
    """Shared state passed across nodes in the Lung CT multi-agent graph."""

    study_id: str
    clinical_context: Literal["screening", "incidental", "unknown"]
    risk_level: Literal["low", "high", "unknown"]
    task: Literal["full_read", "qa", "follow_up"]
    question: str | None
    preprocess: dict | None        # spacing, lung_volume_ml, paths
    nodules: list[dict]            # detect_nodules output
    fibrosis: dict | None          # segment_fibrosis output
    guideline_hits: list[dict]     # guideline citations + sources
    draft_report: dict | None
    critic_issues: list[str]
    revision_count: int
    status: Literal["processing", "awaiting_review", "approved", "failed"]


def create_initial_state(
    study_id: str,
    *,
    clinical_context: Literal["screening", "incidental", "unknown"] = "unknown",
    risk_level: Literal["low", "high", "unknown"] = "unknown",
    task: Literal["full_read", "qa", "follow_up"] = "full_read",
    question: str | None = None,
) -> CaseState:
    """Create a default initialized CaseState for a CT study."""
    return {
        "study_id": study_id,
        "clinical_context": clinical_context,
        "risk_level": risk_level,
        "task": task,
        "question": question,
        "preprocess": None,
        "nodules": [],
        "fibrosis": None,
        "guideline_hits": [],
        "draft_report": None,
        "critic_issues": [],
        "revision_count": 0,
        "status": "processing",
    }


def human_review_node(state: CaseState) -> dict[str, Any]:
    """Hold workflow at human_review with status='awaiting_review' until physician approval."""
    if state.get("status") == "approved":
        return {"status": "approved"}
    return {"status": "awaiting_review"}


def approve_case_state(state: CaseState) -> CaseState:
    """Transition an awaiting_review CaseState to approved upon physician confirmation."""
    updated = dict(state)
    updated["status"] = "approved"
    return updated  # type: ignore[return-value]


def build_graph(
    *,
    writer_fn: Callable[[CaseState], dict[str, Any]] | None = None,
    llm_judge: Callable[[dict[str, Any], CaseState], list[str]] | None = None,
    checkpointer: Any = None,
    interrupt_before: Sequence[str] | None = None,
):
    """Compile the Lung CT LangGraph workflow:
    Supervisor -> Vision -> Guideline -> Writer <-> Critic -> human_review.
    """
    from agents.critic import critic_node, route_after_critic
    from agents.guideline import guideline_node
    from agents.supervisor import route_from_supervisor, supervisor_node
    from agents.vision import vision_node
    from agents.writer import writer_node

    builder = StateGraph(CaseState)

    def _writer_step(state: CaseState) -> dict[str, Any]:
        return writer_node(state, report_generator=writer_fn)

    def _critic_step(state: CaseState) -> dict[str, Any]:
        return critic_node(state, llm_judge=llm_judge)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("vision", vision_node)
    builder.add_node("guideline", guideline_node)
    builder.add_node("writer", _writer_step)
    builder.add_node("critic", _critic_step)
    builder.add_node("human_review", human_review_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "vision": "vision",
            "guideline": "guideline",
            "failed": END,
        },
    )
    builder.add_edge("vision", "guideline")
    builder.add_edge("guideline", "writer")
    builder.add_edge("writer", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "writer": "writer",
            "human_review": "human_review",
        },
    )
    builder.add_edge("human_review", END)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=list(interrupt_before) if interrupt_before else None,
    )
