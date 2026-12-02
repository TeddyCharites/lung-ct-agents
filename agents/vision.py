"""Vision Agent node invoking MCP Vision tools (preprocess, nodule, fibrosis)."""

from __future__ import annotations

from typing import Any

from agents.graph import CaseState
from mcp_server.server import call_mcp_tool_sync


def vision_node(state: CaseState) -> dict[str, Any]:
    """Run CT preprocessing, nodule detection, and fibrosis segmentation via MCP Server."""
    study_id = state["study_id"]
    existing_preprocess = state.get("preprocess") or {}
    input_path = (existing_preprocess.get("paths") or {}).get("input_path")

    preprocess_res = call_mcp_tool_sync(
        "preprocess_ct",
        {"study_id": study_id, "input_path": input_path},
    )

    paths = preprocess_res.get("paths") or {}
    ct_path = paths.get("resampled_ct")
    lung_mask_path = paths.get("lung_mask")

    nodule_res = call_mcp_tool_sync(
        "detect_nodules",
        {
            "study_id": study_id,
            "ct_path": ct_path,
            "lung_mask_path": lung_mask_path,
        },
    )

    fibrosis_res = call_mcp_tool_sync(
        "segment_fibrosis",
        {
            "study_id": study_id,
            "ct_path": ct_path,
            "lung_mask_path": lung_mask_path,
        },
    )

    return {
        "preprocess": preprocess_res,
        "nodules": nodule_res.get("nodules", []),
        "fibrosis": fibrosis_res.get("fibrosis"),
    }
