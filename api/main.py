"""FastAPI backend exposing Lung CT study ingestion, analysis, HITL approval, and QA chat."""

from __future__ import annotations

import copy
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.database import get_db, init_db
from api.models import StudyRecord
from api.schemas import (
    ApproveRequest,
    ChatRequest,
    ChatResponse,
    StudyResponse,
    StudySummary,
    VolumeInfoResponse,
)
from api.services import (
    answer_study_question,
    get_volume_info,
    record_to_response,
    render_axial_slice_png,
    run_study_pipeline,
    save_uploaded_study_file,
)
from scripts.generate_sample_ct import generate_sample_ct


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Lung CT Multi-Agent API",
    version="0.1.0",
    description="FastAPI service for Lung CT nodule detection, fibrosis quantification, Hybrid RAG, and Human-in-the-loop approval.",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/studies", response_model=list[StudySummary])
def list_studies(db: Session = Depends(get_db)) -> list[StudySummary]:
    records = db.scalars(select(StudyRecord).order_by(StudyRecord.created_at.desc())).all()
    summaries: list[StudySummary] = []
    for rec in records:
        vision = rec.vision_json or {}
        fib = vision.get("fibrosis") or {}
        summaries.append(
            StudySummary(
                study_id=rec.study_id,
                clinical_context=rec.clinical_context,
                risk_level=rec.risk_level,
                status=rec.status,
                nodule_count=len(vision.get("nodules") or []),
                fibrosis_percent=fib.get("percent_lung"),
                approved_by=rec.approved_by,
                created_at=rec.created_at,
            )
        )
    return summaries


@app.post("/studies/demo-sample", response_model=StudyResponse)
def create_demo_sample_study(
    clinical_context: str = "screening",
    risk_level: str = "high",
    db: Session = Depends(get_db),
) -> StudyResponse:
    """Generate a synthetic 3D sample CT and run the full multi-agent pipeline."""
    study_id = f"DEMO-{uuid.uuid4().hex[:8].upper()}"
    storage_root = Path(os.getenv("STORAGE_DIR", "./data/storage")) / study_id
    sample_path = generate_sample_ct(storage_root / "raw.nii.gz")

    record = run_study_pipeline(
        db,
        study_id=study_id,
        input_path=sample_path,
        clinical_context=clinical_context,
        risk_level=risk_level,
        task="full_read",
    )
    return record_to_response(record)


@app.post("/studies", response_model=StudyResponse)
async def create_study(
    file: UploadFile = File(...),
    clinical_context: str = Form("unknown"),
    risk_level: str = Form("unknown"),
    study_id: str | None = Form(None),
    db: Session = Depends(get_db),
) -> StudyResponse:
    """Upload a CT volume (.nii/.nii.gz or .zip DICOM), run LangGraph, and stop at awaiting_review."""
    filename = file.filename or "upload.nii.gz"
    lower_name = filename.lower()
    if not (lower_name.endswith(".nii.gz") or lower_name.endswith(".nii") or lower_name.endswith(".zip")):
        raise HTTPException(
            status_code=400,
            detail="Chỉ hỗ trợ file .nii, .nii.gz hoặc .zip chứa chuỗi DICOM.",
        )

    resolved_id = (study_id or f"CT-{uuid.uuid4().hex[:8].upper()}").strip()
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File CT tải lên bị rỗng.")

    try:
        saved_input = save_uploaded_study_file(resolved_id, filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    record = run_study_pipeline(
        db,
        study_id=resolved_id,
        input_path=saved_input,
        clinical_context=clinical_context,
        risk_level=risk_level,
        task="full_read",
    )
    return record_to_response(record)


@app.get("/studies/{study_id}", response_model=StudyResponse)
def get_study(study_id: str, db: Session = Depends(get_db)) -> StudyResponse:
    record = db.get(StudyRecord, study_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ca chụp {study_id}.")
    return record_to_response(record)


@app.post("/studies/{study_id}/approve", response_model=StudyResponse)
def approve_study(
    study_id: str,
    payload: ApproveRequest,
    db: Session = Depends(get_db),
) -> StudyResponse:
    """Physician signs off (and optionally edits) the draft report, transitioning to approved."""
    record = db.get(StudyRecord, study_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ca chụp {study_id}.")

    edited = payload.edited_report is not None
    if payload.edited_report is not None:
        current_report = copy.deepcopy(record.draft_report_json or {})
        if isinstance(payload.edited_report, dict):
            current_report.update(payload.edited_report)
        else:
            current_report["markdown"] = payload.edited_report
        record.draft_report_json = current_report

    approved_at = datetime.now(timezone.utc)
    record.status = "approved"
    record.approved_by = payload.approved_by
    record.approval_notes = payload.notes
    record.approved_at = approved_at

    history = list(record.approval_history_json or [])
    history.append(
        {
            "approved_by": payload.approved_by,
            "notes": payload.notes,
            "approved_at": approved_at.isoformat(),
            "edited": edited,
        }
    )
    record.approval_history_json = history

    db.commit()
    db.refresh(record)
    return record_to_response(record)


@app.post("/studies/{study_id}/chat", response_model=ChatResponse)
def chat_on_study(
    study_id: str,
    payload: ChatRequest,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Answer physician follow-up questions strictly grounded in Vision JSON and guidelines."""
    record = db.get(StudyRecord, study_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ca chụp {study_id}.")

    qa = answer_study_question(record, payload.question)
    now_iso = qa["timestamp"].isoformat()

    history = list(record.chat_history_json or [])
    history.append({"role": "physician", "message": payload.question, "timestamp": now_iso, "citations": []})
    history.append(
        {
            "role": "assistant",
            "message": qa["answer"],
            "timestamp": now_iso,
            "citations": qa["citations"],
        }
    )
    record.chat_history_json = history
    db.commit()

    return ChatResponse(
        study_id=study_id,
        question=payload.question,
        answer=qa["answer"],
        citations=qa["citations"],
        referenced_measurements=qa["referenced_measurements"],
    )


@app.get("/studies/{study_id}/volume-info", response_model=VolumeInfoResponse)
def study_volume_info(study_id: str, db: Session = Depends(get_db)) -> VolumeInfoResponse:
    record = db.get(StudyRecord, study_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ca chụp {study_id}.")
    try:
        info = get_volume_info(record)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return VolumeInfoResponse(**info)


@app.get("/studies/{study_id}/slice/{slice_idx}")
def study_axial_slice(
    study_id: str,
    slice_idx: int,
    overlay: bool = True,
    db: Session = Depends(get_db),
) -> Response:
    record = db.get(StudyRecord, study_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ca chụp {study_id}.")
    try:
        png_bytes = render_axial_slice_png(record, slice_idx=slice_idx, show_overlay=overlay)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=png_bytes, media_type="image/png")
