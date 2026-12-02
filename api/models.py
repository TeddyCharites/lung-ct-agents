"""SQLAlchemy ORM models for storing Lung CT studies and physician audit trails."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from api.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class StudyRecord(Base):
    """Persistent record for a CT study, its Vision/RAG outputs, report, and approval audit."""

    __tablename__ = "studies"

    study_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    clinical_context: Mapped[str] = mapped_column(String(32), default="unknown")
    risk_level: Mapped[str] = mapped_column(String(32), default="unknown")
    task: Mapped[str] = mapped_column(String(32), default="full_read")
    status: Mapped[str] = mapped_column(String(32), default="processing")

    preprocess_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    vision_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    guideline_hits_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    draft_report_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    critic_issues_json: Mapped[list[str]] = mapped_column(JSON, default=list)
    revision_count: Mapped[int] = mapped_column(Integer, default=0)

    approved_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    approval_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    approval_history_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    chat_history_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
