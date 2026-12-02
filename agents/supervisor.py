"""Supervisor Agent node and routing logic for LangGraph orchestration."""

from __future__ import annotations

from typing import Any, Literal

from agents.graph import CaseState

_VALID_CONTEXTS = {"screening", "incidental", "unknown"}
_VALID_RISKS = {"low", "high", "unknown"}
_VALID_TASKS = {"full_read", "qa", "follow_up"}


def supervisor_node(state: CaseState) -> dict[str, Any]:
    """Validate incoming CaseState fields and initialize orchestration defaults."""
    study_id = (state.get("study_id") or "").strip()
    if not study_id:
        return {
            "status": "failed",
            "critic_issues": ["Supervisor: study_id không được để trống."],
        }

    clinical_context = state.get("clinical_context", "unknown")
    if clinical_context not in _VALID_CONTEXTS:
        clinical_context = "unknown"

    risk_level = state.get("risk_level", "unknown")
    if risk_level not in _VALID_RISKS:
        risk_level = "unknown"

    task = state.get("task", "full_read")
    if task not in _VALID_TASKS:
        task = "full_read"

    return {
        "study_id": study_id,
        "clinical_context": clinical_context,
        "risk_level": risk_level,
        "task": task,
        "nodules": list(state.get("nodules") or []),
        "guideline_hits": list(state.get("guideline_hits") or []),
        "critic_issues": list(state.get("critic_issues") or []),
        "revision_count": int(state.get("revision_count") or 0),
        "status": "processing",
    }


def route_from_supervisor(state: CaseState) -> Literal["vision", "guideline", "failed"]:
    """Route to Vision by default, or Guideline directly for QA with existing Vision results."""
    if state.get("status") == "failed":
        return "failed"

    has_vision_data = state.get("preprocess") is not None and (
        bool(state.get("nodules")) or state.get("fibrosis") is not None
    )
    if state.get("task") == "qa" and has_vision_data:
        return "guideline"

    return "vision"
