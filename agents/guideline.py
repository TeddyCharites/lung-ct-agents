"""Guideline Agent node querying clinical guidelines via MCP Hybrid RAG."""

from __future__ import annotations

from typing import Any

from agents.graph import CaseState
from mcp_server.server import call_mcp_tool_sync


def build_guideline_query(state: CaseState) -> str:
    """Build a focused clinical guideline query from Vision outputs and study context."""
    parts: list[str] = []
    clinical_context = state.get("clinical_context", "unknown")
    if clinical_context != "unknown":
        parts.append(clinical_context)

    for nodule in state.get("nodules") or []:
        density = nodule.get("density")
        lobe = nodule.get("lobe")
        diameter = nodule.get("diameter_mm")
        if density:
            parts.append(str(density))
        if lobe:
            parts.append(str(lobe))
        if diameter is not None:
            parts.append(f"nodule {diameter} mm")

    fibrosis = state.get("fibrosis") or {}
    if fibrosis:
        parts.append("fibrosis")
        patterns = fibrosis.get("patterns") or {}
        if patterns.get("reticulation_honeycombing", 0) > 0:
            parts.append("reticulation honeycombing ipf")
        if patterns.get("ground_glass", 0) > 0:
            parts.append("ground_glass")

    if state.get("question"):
        parts.append(str(state["question"]))

    return " ".join(parts) if parts else "lung nodule fibrosis guideline"


def guideline_node(state: CaseState) -> dict[str, Any]:
    """Retrieve matching clinical guideline excerpts through MCP search_guidelines."""
    query = build_guideline_query(state)
    result = call_mcp_tool_sync(
        "search_guidelines",
        {
            "query": query,
            "clinical_context": state.get("clinical_context", "unknown"),
            "risk_level": state.get("risk_level", "unknown"),
            "top_k": 3,
        },
    )
    return {"guideline_hits": result.get("hits", [])}
