"""Tests for MCP Server tools, Critic Layer 1 & 2, and LangGraph revision loop."""

from __future__ import annotations

import asyncio
from typing import Any

from agents.critic import critic_node, verify_numeric_accuracy, verify_report_quality
from agents.graph import CaseState, approve_case_state, build_graph, create_initial_state
from agents.writer import generate_draft_report
from mcp_server.server import call_mcp_tool_sync, mcp


def _build_valid_state() -> CaseState:
    state = create_initial_state("CT-000123", clinical_context="screening", risk_level="high")
    state["preprocess"] = call_mcp_tool_sync("preprocess_ct", {"study_id": "CT-000123"})
    state["nodules"] = call_mcp_tool_sync("detect_nodules", {"study_id": "CT-000123"})["nodules"]
    state["fibrosis"] = call_mcp_tool_sync("segment_fibrosis", {"study_id": "CT-000123"})["fibrosis"]
    state["guideline_hits"] = call_mcp_tool_sync(
        "search_guidelines",
        {"query": "screening solid RUL nodule 8.2 mm fibrosis", "clinical_context": "screening"},
    )["hits"]
    state["draft_report"] = generate_draft_report(state)
    return state


def test_mcp_server_tools_and_schema() -> None:
    """Verify MCP server registers all 4 tools and mock Vision outputs match README 5.2."""
    tools = asyncio.run(mcp.list_tools())
    tool_names = {tool.name for tool in tools}
    assert tool_names == {
        "preprocess_ct",
        "detect_nodules",
        "segment_fibrosis",
        "search_guidelines",
    }

    nodules_res = call_mcp_tool_sync("detect_nodules", {"study_id": "CT-000123"})
    assert nodules_res["study_id"] == "CT-000123"
    assert nodules_res["model_versions"] == {"nodule": "retinanet3d-monai-v1"}
    assert nodules_res["warnings"] == []
    assert len(nodules_res["nodules"]) == 1
    nodule = nodules_res["nodules"][0]
    assert set(nodule.keys()) == {
        "id",
        "center_mm",
        "diameter_mm",
        "volume_mm3",
        "density",
        "lobe",
        "confidence",
    }
    assert nodule["diameter_mm"] == 8.2

    fibrosis_res = call_mcp_tool_sync("segment_fibrosis", {"study_id": "CT-000123"})
    assert fibrosis_res["study_id"] == "CT-000123"
    assert fibrosis_res["model_versions"] == {"fibrosis": "nnunet-ild-v1"}
    assert fibrosis_res["warnings"] == []
    fib = fibrosis_res["fibrosis"]
    assert fib["percent_lung"] == 18.4
    assert set(fib["by_lobe"].keys()) == {"RUL", "RML", "RLL", "LUL", "LLL"}
    assert set(fib["patterns"].keys()) == {"reticulation_honeycombing", "ground_glass"}


def test_critic_layer1_catches_wrong_nodule_diameter() -> None:
    """Critic Layer 1 must flag when Writer changes nodule diameter from 8.2 mm to 12.5 mm."""
    state = _build_valid_state()
    assert critic_node(state)["critic_issues"] == []

    # Case A: altered in both structured findings and text
    corrupted = dict(state["draft_report"])  # type: ignore[arg-type]
    corrupted["markdown"] = corrupted["markdown"].replace("8.2 mm", "12.5 mm")
    corrupted["impression"] = corrupted["impression"].replace("8.2 mm", "12.5 mm")
    corrupted_findings = {
        "nodules": [{**state["nodules"][0], "diameter_mm": 12.5}],
        "fibrosis": state["fibrosis"],
    }
    corrupted["findings"] = corrupted_findings
    state["draft_report"] = corrupted

    issues = critic_node(state)["critic_issues"]
    assert issues, "Expected Critic Layer 1 to catch 12.5 mm vs 8.2 mm mismatch"
    assert any("12.5" in issue for issue in issues)

    # Case B: altered ONLY in markdown prose while structured findings stays 8.2
    prose_corrupted = _build_valid_state()
    prose_report = dict(prose_corrupted["draft_report"])  # type: ignore[arg-type]
    prose_report["markdown"] = prose_report["markdown"].replace("8.2 mm", "12.5 mm")
    prose_corrupted["draft_report"] = prose_report
    prose_issues = verify_numeric_accuracy(prose_report, prose_corrupted)
    assert any("12.5" in issue for issue in prose_issues)


def test_critic_layer1_catches_wrong_fibrosis_and_respects_tolerance() -> None:
    """Verify Critic catches fibrosis % errors (>0.1) and allows rounding within ±0.1."""
    state = _build_valid_state()
    bad_report = dict(state["draft_report"])  # type: ignore[arg-type]
    bad_report["markdown"] = bad_report["markdown"].replace("18.4%", "25.0%")
    bad_issues = verify_numeric_accuracy(bad_report, state)
    assert any("25.0" in issue for issue in bad_issues)

    # Within ±0.1 tolerance: 8.2 -> 8.25, 18.4 -> 18.5
    rounded_state = _build_valid_state()
    rounded_report = dict(rounded_state["draft_report"])  # type: ignore[arg-type]
    rounded_report["markdown"] = (
        rounded_report["markdown"]
        .replace("8.2 mm", "8.25 mm")
        .replace("18.4%", "18.5%")
    )
    rounded_report["impression"] = (
        rounded_report["impression"]
        .replace("8.2 mm", "8.25 mm")
        .replace("18.4%", "18.5%")
    )
    rounded_report["findings"] = {
        "nodules": [{**rounded_state["nodules"][0], "diameter_mm": 8.25}],
        "fibrosis": {**rounded_state["fibrosis"], "percent_lung": 18.5},  # type: ignore[dict-item]
    }
    assert verify_numeric_accuracy(rounded_report, rounded_state) == []


def test_critic_layer2_checks_citations_caution_and_limitations() -> None:
    """Verify Critic Layer 2 flags missing citations, overconfident diagnosis, and missing limitations."""
    state = _build_valid_state()
    bad_quality = dict(state["draft_report"])  # type: ignore[arg-type]
    bad_quality["citations"] = []
    bad_quality["recommendations"] = ["Theo dõi định kỳ."]
    bad_quality["impression"] = "Chẩn đoán xác định ung thư phổi thùy RUL."
    bad_quality["limitations"] = ""
    bad_quality["markdown"] = "Nốt phổi 8.2 mm, xơ phổi 18.4%. Chẩn đoán xác định ung thư."

    issues = verify_report_quality(bad_quality, state)
    assert any("trích dẫn" in i for i in issues)
    assert any("thận trọng" in i for i in issues)
    assert any("Giới hạn" in i for i in issues)


def test_full_langgraph_pipeline_happy_path() -> None:
    """Run Supervisor -> Vision -> Guideline -> Writer -> Critic -> human_review end-to-end."""
    graph = build_graph()
    initial = create_initial_state("CT-000123", clinical_context="screening", risk_level="high")
    result = graph.invoke(initial)

    assert result["status"] == "awaiting_review"
    assert result["critic_issues"] == []
    assert result["revision_count"] == 0
    assert result["nodules"][0]["diameter_mm"] == 8.2
    assert result["fibrosis"]["percent_lung"] == 18.4
    assert len(result["guideline_hits"]) > 0
    assert result["draft_report"] is not None

    approved = approve_case_state(result)
    assert approved["status"] == "approved"


def test_writer_critic_revision_loop_recovers_from_12_5_error() -> None:
    """Simulate Writer outputting 12.5 mm initially, Critic catching it, and Writer fixing it."""
    calls = {"count": 0}

    def faulty_then_fixed_writer(state: CaseState) -> dict[str, Any]:
        calls["count"] += 1
        report = generate_draft_report(state)
        if not state.get("critic_issues"):
            # Deliberately hallucinate 8.2 mm -> 12.5 mm on first pass
            report["markdown"] = report["markdown"].replace("8.2 mm", "12.5 mm")
            report["impression"] = report["impression"].replace("8.2 mm", "12.5 mm")
            report["findings"]["nodules"][0]["diameter_mm"] = 12.5
        return report

    graph = build_graph(writer_fn=faulty_then_fixed_writer)
    initial = create_initial_state("CT-000123", clinical_context="screening", risk_level="high")
    result = graph.invoke(initial)

    assert calls["count"] == 2
    assert result["revision_count"] == 1
    assert result["critic_issues"] == []
    assert result["status"] == "awaiting_review"
    assert result["draft_report"]["findings"]["nodules"][0]["diameter_mm"] == 8.2


def test_writer_critic_stops_after_max_2_revisions() -> None:
    """Verify loop stops at human_review once revision_count >= 2 even if issues persist."""
    calls = {"count": 0}

    def persistently_faulty_writer(state: CaseState) -> dict[str, Any]:
        calls["count"] += 1
        report = generate_draft_report(state)
        report["markdown"] = report["markdown"].replace("8.2 mm", "12.5 mm")
        report["impression"] = report["impression"].replace("8.2 mm", "12.5 mm")
        report["findings"]["nodules"][0]["diameter_mm"] = 12.5
        return report

    graph = build_graph(writer_fn=persistently_faulty_writer)
    initial = create_initial_state("CT-000123", clinical_context="screening", risk_level="high")
    result = graph.invoke(initial)

    # Initial write (rev 0) + revision 1 (rev 1) + revision 2 (rev 2) -> stops at human_review
    assert calls["count"] == 3
    assert result["revision_count"] == 2
    assert len(result["critic_issues"]) > 0
    assert any("12.5" in issue for issue in result["critic_issues"])
    assert result["status"] == "awaiting_review"
