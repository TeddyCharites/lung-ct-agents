"""Integration tests for FastAPI backend endpoints and evaluation benchmark."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.database import init_db
from api.main import app
from eval.evaluate import run_evaluation
from scripts.generate_sample_ct import generate_sample_ct


def _setup_isolated_client(tmp_path: Path, monkeypatch) -> TestClient:
    db_path = tmp_path / "test_lung_ct.db"
    storage_dir = tmp_path / "storage"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("STORAGE_DIR", str(storage_dir))
    init_db(f"sqlite:///{db_path}")
    return TestClient(app)


def test_health_and_404(tmp_path: Path, monkeypatch) -> None:
    client = _setup_isolated_client(tmp_path, monkeypatch)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    missing = client.get("/studies/NONEXISTENT-ID")
    assert missing.status_code == 404


def test_demo_sample_get_slice_chat_and_approve(tmp_path: Path, monkeypatch) -> None:
    client = _setup_isolated_client(tmp_path, monkeypatch)

    demo_resp = client.post("/studies/demo-sample?clinical_context=screening&risk_level=high")
    assert demo_resp.status_code == 200
    study = demo_resp.json()
    study_id = study["study_id"]
    assert study["status"] == "awaiting_review"
    assert len(study["nodules"]) >= 1
    assert study["fibrosis"]["percent_lung"] > 0
    assert len(study["guideline_hits"]) > 0
    assert study["draft_report"] is not None
    assert study["critic_issues"] == []

    # Verify GET /studies/{study_id} and GET /studies list
    get_resp = client.get(f"/studies/{study_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["study_id"] == study_id

    list_resp = client.get("/studies")
    assert list_resp.status_code == 200
    assert any(item["study_id"] == study_id for item in list_resp.json())

    # Verify axial slice volume-info and PNG rendering
    vol_resp = client.get(f"/studies/{study_id}/volume-info")
    assert vol_resp.status_code == 200
    num_slices = vol_resp.json()["num_slices"]
    assert num_slices > 0

    slice_resp = client.get(f"/studies/{study_id}/slice/{num_slices // 2}?overlay=true")
    assert slice_resp.status_code == 200
    assert slice_resp.headers["content-type"] == "image/png"
    assert slice_resp.content.startswith(b"\x89PNG")

    # Verify QA Chat grounded in Vision & Guidelines
    chat_resp = client.post(
        f"/studies/{study_id}/chat",
        json={"question": "Tại sao nốt này cần theo dõi và tỷ lệ xơ phổi hiện tại là bao nhiêu?"},
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert study_id in chat_data["answer"]
    assert len(chat_data["citations"]) > 0

    # Verify Physician Approve (Human-in-the-loop) with edited report & audit trail
    approve_resp = client.post(
        f"/studies/{study_id}/approve",
        json={
            "approved_by": "BS. Trần Thị B",
            "notes": "Đã kiểm tra lát cắt Axial và xác nhận.",
            "edited_report": "## Báo cáo đã duyệt\nĐã xác nhận kết quả đo đạc.",
        },
    )
    assert approve_resp.status_code == 200
    approved = approve_resp.json()
    assert approved["status"] == "approved"
    assert approved["approved_by"] == "BS. Trần Thị B"
    assert approved["approved_at"] is not None
    assert len(approved["approval_history"]) == 1
    assert approved["approval_history"][0]["edited"] is True
    assert "Báo cáo đã duyệt" in approved["draft_report"]["markdown"]


def test_post_studies_upload_nifti_and_reject_invalid(tmp_path: Path, monkeypatch) -> None:
    client = _setup_isolated_client(tmp_path, monkeypatch)

    bad_resp = client.post(
        "/studies",
        files={"file": ("notes.txt", b"not a ct scan", "text/plain")},
        data={"clinical_context": "screening", "risk_level": "low"},
    )
    assert bad_resp.status_code == 400

    sample_file = generate_sample_ct(tmp_path / "upload_sample.nii.gz")
    upload_resp = client.post(
        "/studies",
        files={"file": ("upload_sample.nii.gz", sample_file.read_bytes(), "application/gzip")},
        data={"clinical_context": "incidental", "risk_level": "high", "study_id": "CT-UPLOAD-01"},
    )
    assert upload_resp.status_code == 200
    data = upload_resp.json()
    assert data["study_id"] == "CT-UPLOAD-01"
    assert data["status"] == "awaiting_review"
    assert data["clinical_context"] == "incidental"
    assert len(data["nodules"]) >= 1


def test_evaluation_benchmark_metrics() -> None:
    """Verify eval/evaluate.py benchmark detects 100% injected errors and Lung-RADS accuracy."""
    summary = run_evaluation()
    assert summary["total_cases"] >= 5
    assert summary["critic_detection_rate"] == 1.0
    assert summary["critic_clean_pass_rate"] == 1.0
    assert summary["lung_rads_accuracy"] == 1.0
