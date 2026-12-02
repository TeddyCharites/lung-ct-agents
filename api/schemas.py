"""Pydantic v2 request and response schemas for the Lung CT FastAPI service."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ApprovalAuditEntry(BaseModel):
    approved_by: str
    notes: str | None = None
    approved_at: datetime
    edited: bool = False


class ChatTurn(BaseModel):
    role: Literal["physician", "assistant"]
    message: str
    timestamp: datetime
    citations: list[str] = Field(default_factory=list)


class StudySummary(BaseModel):
    study_id: str
    clinical_context: str
    risk_level: str
    status: str
    nodule_count: int
    fibrosis_percent: float | None = None
    approved_by: str | None = None
    created_at: datetime


class StudyResponse(BaseModel):
    study_id: str
    clinical_context: str
    risk_level: str
    task: str
    status: str
    preprocess: dict[str, Any] | None = None
    vision_json: dict[str, Any] | None = None
    nodules: list[dict[str, Any]] = Field(default_factory=list)
    fibrosis: dict[str, Any] | None = None
    guideline_hits: list[dict[str, Any]] = Field(default_factory=list)
    draft_report: dict[str, Any] | None = None
    critic_issues: list[str] = Field(default_factory=list)
    revision_count: int = 0
    approved_by: str | None = None
    approval_notes: str | None = None
    approved_at: datetime | None = None
    approval_history: list[ApprovalAuditEntry] = Field(default_factory=list)
    chat_history: list[ChatTurn] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class ApproveRequest(BaseModel):
    approved_by: str = Field(..., min_length=1, description="Tên hoặc mã bác sĩ ký duyệt")
    notes: str | None = Field(default=None, description="Ghi chú lâm sàng khi phê duyệt")
    edited_report: dict[str, Any] | str | None = Field(
        default=None,
        description="Nội dung báo cáo bác sĩ đã chỉnh sửa (dict hoặc markdown string)",
    )


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Câu hỏi của bác sĩ về ca bệnh")


class ChatResponse(BaseModel):
    study_id: str
    question: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    referenced_measurements: dict[str, Any] = Field(default_factory=dict)


class VolumeInfoResponse(BaseModel):
    study_id: str
    num_slices: int
    shape_zyx: list[int]
    spacing_xyz: list[float]
