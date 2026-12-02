"""Writer Agent node synthesizing a structured draft radiology report."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from agents.graph import CaseState

DEFAULT_LIMITATIONS = (
    "Giới hạn: Đây là báo cáo nháp hỗ trợ từ hệ đa tác tử dựa trên kết quả suy luận tự động. "
    "Bác sĩ chẩn đoán hình ảnh cần đối chiếu trực tiếp trên lát cắt CT gốc và bối cảnh lâm sàng trước khi phê duyệt."
)


def _format_nodule_line(nodule: dict[str, Any]) -> str:
    center = nodule.get("center_mm") or []
    center_str = ", ".join(str(coord) for coord in center)
    return (
        f"- Nốt #{nodule.get('id')}: thùy {nodule.get('lobe')}, mật độ {nodule.get('density')}, "
        f"đường kính {nodule.get('diameter_mm')} mm, thể tích {nodule.get('volume_mm3')} mm3, "
        f"tọa độ [{center_str}] mm, độ tin cậy {nodule.get('confidence')}."
    )


def _format_fibrosis_lines(fibrosis: dict[str, Any]) -> list[str]:
    by_lobe = fibrosis.get("by_lobe") or {}
    patterns = fibrosis.get("patterns") or {}
    lobe_parts = [f"{lobe}: {val}%" for lobe, val in by_lobe.items()]
    lines = [f"- Tỷ lệ xơ phổi toàn phổi: {fibrosis.get('percent_lung')}%."]
    if lobe_parts:
        lines.append(f"- Phân bố theo thùy: {', '.join(lobe_parts)}.")
    if patterns:
        lines.append(
            "- Thành phần tổn thương: "
            f"lưới/tổ ong {patterns.get('reticulation_honeycombing')}%, "
            f"kính mờ {patterns.get('ground_glass')}%."
        )
    return lines


def generate_draft_report(state: CaseState) -> dict[str, Any]:
    """Build a deterministic structured + Markdown draft report strictly from Vision & RAG outputs."""
    study_id = state["study_id"]
    clinical_context = state.get("clinical_context", "unknown")
    nodules = copy.deepcopy(list(state.get("nodules") or []))
    fibrosis = copy.deepcopy(state.get("fibrosis"))
    guideline_hits = list(state.get("guideline_hits") or [])

    citations = [hit["citation"] for hit in guideline_hits if hit.get("citation")]
    citation_str = " ".join(citations)

    nodule_lines = [_format_nodule_line(n) for n in nodules] or ["- Không ghi nhận nốt phổi vượt ngưỡng phát hiện."]
    fibrosis_lines = _format_fibrosis_lines(fibrosis) if fibrosis else ["- Không có dữ liệu định lượng xơ phổi."]

    impression_parts: list[str] = []
    if nodules:
        first = nodules[0]
        impression_parts.append(
            f"Ghi nhận {len(nodules)} nốt phổi (nốt #{first.get('id')} tại thùy {first.get('lobe')}, "
            f"kích thước {first.get('diameter_mm')} mm, thể tích {first.get('volume_mm3')} mm3), "
            "cần cân nhắc theo dõi và đánh giá thêm theo hướng dẫn lâm sàng."
        )
    if fibrosis:
        impression_parts.append(
            f"Ghi nhận tổn thương xơ phổi chiếm {fibrosis.get('percent_lung')}% thể tích phổi, "
            "đề nghị bác sĩ lâm sàng và chẩn đoán hình ảnh đối chiếu bệnh sử để loại trừ bệnh phổi kẽ."
        )
    if citation_str:
        impression_parts.append(f"Tham khảo: {citation_str}")
    impression = " ".join(impression_parts) or "Chưa ghi nhận bất thường nổi bật từ dữ liệu công cụ Vision."

    recommendations: list[str] = []
    for hit in guideline_hits:
        excerpt = hit.get("excerpt", "").strip()
        cit = hit.get("citation", "").strip()
        if excerpt:
            recommendations.append(f"{excerpt} {cit}".strip())
    if not recommendations:
        recommendations.append("Đề nghị bác sĩ chẩn đoán hình ảnh xem xét trực tiếp phim CT gốc.")

    markdown_sections = [
        f"## Báo cáo nháp CT Ngực — {study_id}",
        f"**Ngữ cảnh lâm sàng:** {clinical_context}",
        "",
        "### Mô tả tổn thương nốt phổi",
        *nodule_lines,
        "",
        "### Định lượng xơ phổi",
        *fibrosis_lines,
        "",
        "### Kết luận gợi ý (Chờ bác sĩ duyệt)",
        impression,
        "",
        "### Khuyến nghị tham khảo",
        *[f"- {rec}" for rec in recommendations],
        "",
        "### Giới hạn",
        DEFAULT_LIMITATIONS,
    ]

    return {
        "study_id": study_id,
        "clinical_context": clinical_context,
        "findings": {
            "nodules": nodules,
            "fibrosis": fibrosis,
        },
        "impression": impression,
        "recommendations": recommendations,
        "citations": citations,
        "limitations": DEFAULT_LIMITATIONS,
        "markdown": "\n".join(markdown_sections),
    }


def writer_node(
    state: CaseState,
    report_generator: Callable[[CaseState], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate or revise the draft report, incrementing revision_count on revisions."""
    is_revision = state.get("draft_report") is not None and bool(state.get("critic_issues"))
    revision_count = int(state.get("revision_count") or 0)
    if is_revision:
        revision_count += 1

    generator = report_generator or generate_draft_report
    draft_report = generator(state)

    return {
        "draft_report": draft_report,
        "revision_count": revision_count,
    }
