"""Service layer for study ingestion, LangGraph execution, QA chat, and slice rendering."""

from __future__ import annotations

import io
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
from PIL import Image
from sqlalchemy.orm import Session

from agents.graph import CaseState, build_graph, create_initial_state
from api.models import StudyRecord
from api.schemas import StudyResponse
from mcp_server.tools import search_guidelines

_DEFAULT_STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "./data/storage"))


def save_uploaded_study_file(study_id: str, filename: str, content: bytes, storage_dir: Path | None = None) -> Path:
    """Persist uploaded .nii/.nii.gz or .zip (DICOM) safely under storage_dir/study_id."""
    root = (storage_dir or Path(os.getenv("STORAGE_DIR", str(_DEFAULT_STORAGE_DIR)))) / study_id
    root.mkdir(parents=True, exist_ok=True)

    lower_name = filename.lower()
    if lower_name.endswith(".zip"):
        dicom_dir = root / "dicom"
        dicom_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                # Guard against Zip Slip path traversal
                dest = (dicom_dir / Path(member.filename).name).resolve()
                if not str(dest).startswith(str(dicom_dir.resolve())):
                    raise ValueError(f"Unsafe archive member path: {member.filename}")
                dest.write_bytes(zf.read(member))
        return dicom_dir

    suffix = ".nii.gz" if lower_name.endswith(".nii.gz") else ".nii"
    target = root / f"raw{suffix}"
    target.write_bytes(content)
    return target


def build_vision_json(state: CaseState) -> dict[str, Any]:
    """Assemble README Section 5.2 compliant vision_json payload from CaseState."""
    preprocess = state.get("preprocess") or {}
    return {
        "study_id": state["study_id"],
        "model_versions": {
            "nodule": "retinanet3d-monai-v1",
            "fibrosis": "nnunet-ild-v1",
        },
        "nodules": list(state.get("nodules") or []),
        "fibrosis": state.get("fibrosis"),
        "warnings": list(preprocess.get("warnings") or []),
    }


def run_study_pipeline(
    db: Session,
    *,
    study_id: str,
    input_path: Path,
    clinical_context: str = "unknown",
    risk_level: str = "unknown",
    task: str = "full_read",
) -> StudyRecord:
    """Execute the full LangGraph pipeline on input_path and store results in SQLite."""
    initial_state = create_initial_state(
        study_id=study_id,
        clinical_context=clinical_context,  # type: ignore[arg-type]
        risk_level=risk_level,  # type: ignore[arg-type]
        task=task,  # type: ignore[arg-type]
    )
    initial_state["preprocess"] = {"paths": {"input_path": str(input_path)}}

    graph = build_graph()
    final_state: CaseState = graph.invoke(initial_state)
    vision_json = build_vision_json(final_state)

    record = db.get(StudyRecord, study_id)
    if record is None:
        record = StudyRecord(study_id=study_id)
        db.add(record)

    record.clinical_context = final_state["clinical_context"]
    record.risk_level = final_state["risk_level"]
    record.task = final_state["task"]
    record.status = final_state["status"]
    record.preprocess_json = final_state.get("preprocess")
    record.vision_json = vision_json
    record.guideline_hits_json = list(final_state.get("guideline_hits") or [])
    record.draft_report_json = final_state.get("draft_report")
    record.critic_issues_json = list(final_state.get("critic_issues") or [])
    record.revision_count = int(final_state.get("revision_count") or 0)
    db.commit()
    db.refresh(record)
    return record


def record_to_response(record: StudyRecord) -> StudyResponse:
    """Convert ORM StudyRecord into API StudyResponse."""
    vision_json = record.vision_json or {}
    return StudyResponse(
        study_id=record.study_id,
        clinical_context=record.clinical_context,
        risk_level=record.risk_level,
        task=record.task,
        status=record.status,
        preprocess=record.preprocess_json,
        vision_json=vision_json,
        nodules=list(vision_json.get("nodules") or []),
        fibrosis=vision_json.get("fibrosis"),
        guideline_hits=list(record.guideline_hits_json or []),
        draft_report=record.draft_report_json,
        critic_issues=list(record.critic_issues_json or []),
        revision_count=record.revision_count,
        approved_by=record.approved_by,
        approval_notes=record.approval_notes,
        approved_at=record.approved_at,
        approval_history=list(record.approval_history_json or []),
        chat_history=list(record.chat_history_json or []),
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def answer_study_question(record: StudyRecord, question: str) -> dict[str, Any]:
    """Answer physician QA strictly grounded in record.vision_json and record.guideline_hits_json."""
    vision = record.vision_json or {}
    nodules = list(vision.get("nodules") or [])
    fibrosis = vision.get("fibrosis") or {}
    stored_hits = list(record.guideline_hits_json or [])

    q_lower = question.lower()
    # Supplement with fresh Hybrid RAG search using the question + study context
    rag_res = search_guidelines(
        query=f"{question} {record.clinical_context}",
        clinical_context=record.clinical_context,
        risk_level=record.risk_level,
        top_k=2,
    )
    extra_hits = rag_res.get("hits") or []
    merged_hits = stored_hits + [
        h for h in extra_hits if h.get("citation") not in {s.get("citation") for s in stored_hits}
    ]

    citations = [h["citation"] for h in merged_hits if h.get("citation")]
    answer_parts: list[str] = []

    if nodules and any(k in q_lower for k in ("nốt", "nodule", "lung-rads", "fleischner", "4a", "4b", "kích thước", "tại sao")):
        n = nodules[0]
        answer_parts.append(
            f"Theo kết quả công cụ Vision cho ca {record.study_id}, nốt #{n.get('id')} tại thùy {n.get('lobe')} "
            f"có mật độ {n.get('density')}, đường kính {n.get('diameter_mm')} mm, thể tích {n.get('volume_mm3')} mm3 "
            f"(độ tin cậy {n.get('confidence')})."
        )
        diam = float(n.get("diameter_mm", 0.0))
        if 8.0 <= diam < 15.0 and n.get("density") == "solid":
            answer_parts.append(
                "Với nốt đặc kích thước từ 8 mm đến dưới 15 mm, hướng dẫn xếp vào nhóm nghi ngờ "
                "(Lung-RADS 4A trong bối cảnh tầm soát, hoặc ngưỡng > 8 mm theo Fleischner 2017 với nốt tình cờ), "
                "khuyến nghị theo dõi CT sau 3 tháng hoặc cân nhắc PET/CT tùy đánh giá bác sĩ."
            )

    if fibrosis and any(k in q_lower for k in ("xơ", "fibrosis", "thùy", "lobe", "ipf", "ild", "kính mờ", "lưới")):
        by_lobe = fibrosis.get("by_lobe") or {}
        patterns = fibrosis.get("patterns") or {}
        lobe_summary = ", ".join(f"{k}: {v}%" for k, v in by_lobe.items())
        answer_parts.append(
            f"Kết quả định lượng xơ phổi toàn phổi là {fibrosis.get('percent_lung')}% "
            f"(lưới/tổ ong: {patterns.get('reticulation_honeycombing')}%, kính mờ: {patterns.get('ground_glass')}%). "
            f"Phân bố theo 5 thùy: {lobe_summary}."
        )

    if not answer_parts:
        if nodules:
            n = nodules[0]
            answer_parts.append(
                f"Dữ liệu Vision ca {record.study_id} ghi nhận {len(nodules)} nốt phổi "
                f"(nốt #{n.get('id')} tại {n.get('lobe')}, đường kính {n.get('diameter_mm')} mm)"
            )
        if fibrosis:
            answer_parts.append(
                f"Tỷ lệ xơ toàn phổi đạt {fibrosis.get('percent_lung')}%."
            )

    if merged_hits:
        top_hit = merged_hits[0]
        answer_parts.append(f"Căn cứ hướng dẫn: {top_hit.get('excerpt')} {top_hit.get('citation', '')}".strip())

    answer_parts.append("Lưu ý: Thông tin chỉ mang tính hỗ trợ quyết định, cần bác sĩ đối chiếu trên ảnh CT gốc.")

    return {
        "study_id": record.study_id,
        "question": question,
        "answer": " ".join(answer_parts),
        "citations": citations,
        "referenced_measurements": {
            "nodules": nodules,
            "fibrosis": fibrosis,
        },
        "timestamp": datetime.now(timezone.utc),
    }


def get_volume_info(record: StudyRecord) -> dict[str, Any]:
    """Read preprocessed CT dimensions and spacing for slice navigation."""
    preprocess = record.preprocess_json or {}
    ct_path = Path((preprocess.get("paths") or {}).get("resampled_ct", ""))
    if not ct_path.is_file():
        raise FileNotFoundError(f"Preprocessed CT not found for study {record.study_id}")
    img = sitk.ReadImage(str(ct_path))
    arr = sitk.GetArrayFromImage(img)
    return {
        "study_id": record.study_id,
        "num_slices": int(arr.shape[0]),
        "shape_zyx": [int(d) for d in arr.shape],
        "spacing_xyz": [round(float(s), 4) for s in img.GetSpacing()],
    }


def render_axial_slice_png(record: StudyRecord, slice_idx: int, show_overlay: bool = True) -> bytes:
    """Render an axial CT slice (lung window) with optional fibrosis + nodule overlays as PNG bytes."""
    preprocess = record.preprocess_json or {}
    paths = preprocess.get("paths") or {}
    ct_path = Path(paths.get("resampled_ct", ""))
    mask_path = Path(paths.get("lung_mask", ""))
    if not ct_path.is_file():
        raise FileNotFoundError(f"Preprocessed CT not found for study {record.study_id}")

    ct_img = sitk.ReadImage(str(ct_path))
    ct_arr = sitk.GetArrayFromImage(ct_img).astype(np.float32)
    spacing = ct_img.GetSpacing()

    z = max(0, min(int(slice_idx), ct_arr.shape[0] - 1))
    sl = ct_arr[z]
    norm = np.clip((sl + 1000.0) / 1400.0, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)

    if show_overlay:
        in_lung = np.ones_like(sl, dtype=bool)
        if mask_path.is_file():
            mask_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))
            in_lung = mask_arr[z] > 0

        # Fibrosis overlay: ground-glass (amber/yellow) & reticulation (orange-red)
        ggo = in_lung & (sl >= -750.0) & (sl < -300.0)
        retic = in_lung & (sl >= -300.0) & (sl <= -100.0)
        rgb[ggo, 0] = np.clip(rgb[ggo, 0] * 0.5 + 125, 0, 255).astype(np.uint8)
        rgb[ggo, 1] = np.clip(rgb[ggo, 1] * 0.5 + 105, 0, 255).astype(np.uint8)
        rgb[retic, 0] = np.clip(rgb[retic, 0] * 0.4 + 150, 0, 255).astype(np.uint8)
        rgb[retic, 1] = np.clip(rgb[retic, 1] * 0.4 + 55, 0, 255).astype(np.uint8)

        # Nodule highlight ring/fill in bright cyan/green around detected nodules near slice z
        vision = record.vision_json or {}
        yy, xx = np.ogrid[: sl.shape[0], : sl.shape[1]]
        for nodule in vision.get("nodules") or []:
            center = nodule.get("center_mm") or []
            diam = float(nodule.get("diameter_mm") or 6.0)
            if len(center) == 3:
                cx_vox = center[0] / max(1e-3, spacing[0])
                cy_vox = center[1] / max(1e-3, spacing[1])
                cz_vox = center[2] / max(1e-3, spacing[2])
                rad_vox = max(3.0, (diam / 2.0) / max(1e-3, spacing[0]))
                if abs(z - cz_vox) <= rad_vox + 1.5:
                    dist_sq = (xx - cx_vox) ** 2 + (yy - cy_vox) ** 2
                    ring = (dist_sq <= (rad_vox + 2.0) ** 2) & (dist_sq >= max(0.0, rad_vox - 1.5) ** 2)
                    rgb[ring] = [0, 240, 255]

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()
