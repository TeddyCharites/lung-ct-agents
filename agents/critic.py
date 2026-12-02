"""Critic Agent (Layer 1 rule-based numeric verification + Layer 2 quality checks)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

from agents.graph import CaseState

NUMERIC_TOLERANCE = 0.1
_EPSILON = 1e-9

# Matches standalone integers/floats not attached to alphanumeric identifiers (e.g. mm3, v2022, 4A).
_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_BRACKET_CITATION_PATTERN = re.compile(r"\[[^\[\]]+\]")
_GUIDELINE_YEAR_PATTERN = re.compile(
    r"\b(?:Lung-RADS|Fleischner(?:\s+Society)?|ATS/ERS/JRS/ALAT\s+IPF|IPF|PS3\.15|nnU-Net)\s*(?:v)?\d+(?:\.\d+)?\b",
    re.IGNORECASE,
)
_CITATION_FORMAT_PATTERN = re.compile(r"\[[^\[\]]+,\s*[^\[\]]+,\s*Trang\s*\d+\]", re.IGNORECASE)
_FORBIDDEN_DIAGNOSTIC_PHRASES = (
    "chẩn đoán xác định ung thư",
    "khẳng định ác tính",
    "chắc chắn ung thư",
    "chắc chắn ác tính",
    "definitely malignant",
    "confirmed lung cancer",
)


def _approx_equal(a: float, b: float, tolerance: float = NUMERIC_TOLERANCE) -> bool:
    return abs(a - b) <= tolerance + _EPSILON


def extract_vision_reference_numbers(state: CaseState) -> set[float]:
    """Collect all valid numeric measurements produced by Vision MCP tools."""
    refs: set[float] = set()
    nodules = state.get("nodules") or []
    if nodules:
        refs.add(float(len(nodules)))

    for nodule in nodules:
        for key in ("id", "diameter_mm", "volume_mm3", "confidence"):
            val = nodule.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                refs.add(float(val))
        for coord in nodule.get("center_mm") or []:
            if isinstance(coord, (int, float)) and not isinstance(coord, bool):
                refs.add(float(coord))

    fibrosis = state.get("fibrosis") or {}
    if isinstance(fibrosis, dict):
        pct = fibrosis.get("percent_lung")
        if isinstance(pct, (int, float)) and not isinstance(pct, bool):
            refs.add(float(pct))
        for val in (fibrosis.get("by_lobe") or {}).values():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                refs.add(float(val))
        for val in (fibrosis.get("patterns") or {}).values():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                refs.add(float(val))

    preprocess = state.get("preprocess") or {}
    if isinstance(preprocess, dict):
        vol = preprocess.get("lung_volume_ml")
        if isinstance(vol, (int, float)) and not isinstance(vol, bool):
            refs.add(float(vol))
        for sp in preprocess.get("spacing") or []:
            if isinstance(sp, (int, float)) and not isinstance(sp, bool):
                refs.add(float(sp))

    return refs


def _sanitize_text_for_numeric_extraction(text: str, state: CaseState) -> str:
    """Mask non-measurement tokens (study_id, citations, verbatim guideline quotes)."""
    cleaned = text
    study_id = state.get("study_id")
    if study_id:
        cleaned = cleaned.replace(study_id, " ")

    for hit in state.get("guideline_hits") or []:
        for field in ("citation", "excerpt"):
            snippet = hit.get(field)
            if snippet:
                cleaned = cleaned.replace(snippet, " ")

    cleaned = _BRACKET_CITATION_PATTERN.sub(" ", cleaned)
    cleaned = _GUIDELINE_YEAR_PATTERN.sub(" ", cleaned)
    return cleaned


def extract_numbers_from_report(
    draft_report: dict[str, Any],
    state: CaseState,
) -> list[tuple[str, float]]:
    """Recursively extract all numeric values from structured fields and prose in draft_report."""
    found: list[tuple[str, float]] = []

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key in {"study_id", "citations"}:
                    continue
                next_path = f"{path}.{key}" if path else str(key)
                _walk(val, next_path)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            found.append((path, float(obj)))
        elif isinstance(obj, str):
            sanitized = _sanitize_text_for_numeric_extraction(obj, state)
            for match in _NUMBER_PATTERN.finditer(sanitized):
                found.append((path, float(match.group(0))))

    _walk(draft_report, "")
    return found


def _verify_structured_findings(
    findings: dict[str, Any],
    state: CaseState,
    tolerance: float,
) -> list[str]:
    """Compare structured findings block in draft_report against Vision JSON."""
    issues: list[str] = []
    expected_nodules = state.get("nodules") or []
    reported_nodules = findings.get("nodules")
    if isinstance(reported_nodules, list):
        if len(reported_nodules) != len(expected_nodules):
            issues.append(
                f"Layer 1: Số lượng nốt phổi không khớp (báo cáo: {len(reported_nodules)}, Vision: {len(expected_nodules)})."
            )
        for idx, (rep, exp) in enumerate(zip(reported_nodules, expected_nodules)):
            for field in ("diameter_mm", "volume_mm3", "confidence"):
                if field in rep and field in exp:
                    if not _approx_equal(float(rep[field]), float(exp[field]), tolerance):
                        issues.append(
                            f"Layer 1: Nốt #{exp.get('id', idx + 1)} sai {field} "
                            f"(báo cáo: {rep[field]}, Vision: {exp[field]}, sai số cho phép ±{tolerance})."
                        )
            rep_center = rep.get("center_mm") or []
            exp_center = exp.get("center_mm") or []
            if len(rep_center) == len(exp_center):
                for axis, (rc, ec) in enumerate(zip(rep_center, exp_center)):
                    if not _approx_equal(float(rc), float(ec), tolerance):
                        issues.append(
                            f"Layer 1: Nốt #{exp.get('id', idx + 1)} sai tọa độ center_mm[{axis}] "
                            f"(báo cáo: {rc}, Vision: {ec})."
                        )

    expected_fibrosis = state.get("fibrosis")
    reported_fibrosis = findings.get("fibrosis")
    if isinstance(expected_fibrosis, dict) and isinstance(reported_fibrosis, dict):
        if "percent_lung" in reported_fibrosis and "percent_lung" in expected_fibrosis:
            if not _approx_equal(
                float(reported_fibrosis["percent_lung"]),
                float(expected_fibrosis["percent_lung"]),
                tolerance,
            ):
                issues.append(
                    f"Layer 1: Sai tỷ lệ xơ toàn phổi percent_lung "
                    f"(báo cáo: {reported_fibrosis['percent_lung']}%, Vision: {expected_fibrosis['percent_lung']}%)."
                )
        for group in ("by_lobe", "patterns"):
            rep_map = reported_fibrosis.get(group) or {}
            exp_map = expected_fibrosis.get(group) or {}
            for key, exp_val in exp_map.items():
                if key in rep_map and not _approx_equal(float(rep_map[key]), float(exp_val), tolerance):
                    issues.append(
                        f"Layer 1: Sai chỉ số xơ phổi {group}.{key} "
                        f"(báo cáo: {rep_map[key]}, Vision: {exp_val})."
                    )

    return issues


def verify_numeric_accuracy(
    draft_report: dict[str, Any] | None,
    state: CaseState,
    tolerance: float = NUMERIC_TOLERANCE,
) -> list[str]:
    """Critic Layer 1: verify every number in draft_report against Vision JSON within ±0.1."""
    if not draft_report:
        return ["Layer 1: draft_report bị thiếu hoặc rỗng."]

    issues: list[str] = []
    findings = draft_report.get("findings")
    if isinstance(findings, dict):
        issues.extend(_verify_structured_findings(findings, state, tolerance))

    reference_numbers = extract_vision_reference_numbers(state)
    extracted = extract_numbers_from_report(draft_report, state)
    extracted_values = [val for _, val in extracted]

    for field_path, val in extracted:
        if not any(_approx_equal(val, ref, tolerance) for ref in reference_numbers):
            issues.append(
                f"Layer 1: Số liệu '{val}' tại '{field_path or 'report'}' không khớp với bất kỳ kết quả nào từ công cụ Vision "
                f"(sai số cho phép ±{tolerance})."
            )

    for nodule in state.get("nodules") or []:
        diam = nodule.get("diameter_mm")
        if isinstance(diam, (int, float)) and not any(
            _approx_equal(val, float(diam), tolerance) for val in extracted_values
        ):
            issues.append(
                f"Layer 1: Thiếu số đo đường kính nốt #{nodule.get('id')} ({diam} mm) trong báo cáo nháp."
            )

    fibrosis = state.get("fibrosis") or {}
    pct_lung = fibrosis.get("percent_lung") if isinstance(fibrosis, dict) else None
    if isinstance(pct_lung, (int, float)) and not any(
        _approx_equal(val, float(pct_lung), tolerance) for val in extracted_values
    ):
        issues.append(
            f"Layer 1: Thiếu tỷ lệ xơ phổi toàn phổi ({pct_lung}%) trong báo cáo nháp."
        )

    return list(dict.fromkeys(issues))


def verify_report_quality(
    draft_report: dict[str, Any] | None,
    state: CaseState,
) -> list[str]:
    """Critic Layer 2: check citations format, cautious phrasing, and limitations section."""
    if not draft_report:
        return ["Layer 2: Không có draft_report để đánh giá."]

    issues: list[str] = []
    markdown = str(draft_report.get("markdown") or "")
    impression = str(draft_report.get("impression") or "")
    recommendations_text = " ".join(str(r) for r in (draft_report.get("recommendations") or []))
    citations_list = [str(c) for c in (draft_report.get("citations") or [])]

    combined_text = "\n".join([impression, recommendations_text, markdown, *citations_list])
    if state.get("guideline_hits"):
        if not _CITATION_FORMAT_PATTERN.search(combined_text):
            issues.append(
                "Layer 2: Thiếu trích dẫn chuẩn định dạng [Tên tài liệu, Mục, Trang]."
            )

    lowered = f"{impression}\n{recommendations_text}\n{markdown}".lower()
    for phrase in _FORBIDDEN_DIAGNOSTIC_PHRASES:
        if phrase in lowered:
            issues.append(
                f"Layer 2: Ngôn ngữ chưa thận trọng, xuất hiện cụm khẳng định chẩn đoán '{phrase}'."
            )

    limitations = str(draft_report.get("limitations") or "").strip()
    if not limitations and "giới hạn" not in lowered and "limitations" not in lowered:
        issues.append("Layer 2: Thiếu mục Giới hạn (Limitations) trong báo cáo nháp.")

    return issues


def critic_node(
    state: CaseState,
    llm_judge: Callable[[dict[str, Any], CaseState], list[str]] | None = None,
) -> dict[str, Any]:
    """Run two-layer Critic verification and return updated critic_issues."""
    draft_report = state.get("draft_report")
    issues = verify_numeric_accuracy(draft_report, state, tolerance=NUMERIC_TOLERANCE)
    issues.extend(verify_report_quality(draft_report, state))

    if llm_judge is not None and draft_report is not None:
        issues.extend(llm_judge(draft_report, state))

    return {"critic_issues": list(dict.fromkeys(issues))}


def route_after_critic(state: CaseState) -> Literal["writer", "human_review"]:
    """Route back to Writer if issues remain and revision_count < 2, else human_review."""
    issues = state.get("critic_issues") or []
    revision_count = int(state.get("revision_count") or 0)
    if not issues or revision_count >= 2:
        return "human_review"
    return "writer"
