"""Core tool implementations exposed by the Lung CT MCP Server.

Connects to real Vision (SimpleITK + lungmask + MONAI CUDA AMP) when CT files exist on disk,
and to the real Hybrid RAG retriever (BM25 + Qdrant local + RRF) for clinical guidelines,
while preserving README Section 5.2 structured JSON fallback when no CT file is supplied.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag.hybrid_retriever import get_hybrid_retriever
from vision.fibrosis_segmenter import segment_fibrosis_3d
from vision.nodule_detector import detect_nodules_3d
from vision.preprocess import preprocess_ct_volume


def preprocess_ct(study_id: str, input_path: str | None = None) -> dict[str, Any]:
    """Preprocess a CT study (DICOM/NIfTI, 1mm resampling, [-1000, 400] HU, lungmask)."""
    if input_path and Path(input_path).exists():
        return preprocess_ct_volume(study_id=study_id, input_path=input_path)

    storage_prefix = f"./data/storage/{study_id}"
    return {
        "study_id": study_id,
        "spacing": [1.0, 1.0, 1.0],
        "lung_volume_ml": 4650.0,
        "anonymized": True,
        "paths": {
            "input_path": input_path or f"{storage_prefix}/raw.nii.gz",
            "resampled_ct": f"{storage_prefix}/ct_1mm.nii.gz",
            "lung_mask": f"{storage_prefix}/lung_lobes.nii.gz",
        },
        "warnings": ["Chưa có tệp CT thực tế trên đĩa; trả về metadata tiền xử lý mẫu."],
    }


def detect_nodules(
    study_id: str,
    ct_path: str | None = None,
    lung_mask_path: str | None = None,
) -> dict[str, Any]:
    """Detect 3D pulmonary nodules via MONAI 3D or fallback to README 5.2 mock JSON."""
    if ct_path and Path(ct_path).is_file():
        return detect_nodules_3d(
            study_id=study_id,
            ct_path=ct_path,
            lung_mask_path=lung_mask_path,
        )

    return {
        "study_id": study_id,
        "model_versions": {"nodule": "retinanet3d-monai-v1"},
        "nodules": [
            {
                "id": 1,
                "center_mm": [112.4, 87.0, 203.5],
                "diameter_mm": 8.2,
                "volume_mm3": 289.0,
                "density": "solid",
                "lobe": "RUL",
                "confidence": 0.91,
            }
        ],
        "warnings": [],
    }


def segment_fibrosis(
    study_id: str,
    ct_path: str | None = None,
    lung_mask_path: str | None = None,
) -> dict[str, Any]:
    """Quantify lung fibrosis overall and per-lobe via MONAI 3D or README 5.2 mock JSON."""
    if ct_path and Path(ct_path).is_file():
        return segment_fibrosis_3d(
            study_id=study_id,
            ct_path=ct_path,
            lung_mask_path=lung_mask_path,
        )

    return {
        "study_id": study_id,
        "model_versions": {"fibrosis": "nnunet-ild-v1"},
        "fibrosis": {
            "percent_lung": 18.4,
            "by_lobe": {
                "RUL": 6.1,
                "RML": 9.8,
                "RLL": 31.2,
                "LUL": 7.5,
                "LLL": 29.0,
            },
            "patterns": {
                "reticulation_honeycombing": 12.7,
                "ground_glass": 5.7,
            },
        },
        "warnings": [],
    }


def search_guidelines(
    query: str,
    clinical_context: str = "unknown",
    risk_level: str = "unknown",
    top_k: int = 3,
) -> dict[str, Any]:
    """Search clinical guidelines (Lung-RADS, Fleischner 2017, IPF) via HybridRetriever."""
    retriever = get_hybrid_retriever()
    hits = retriever.search(
        query=query,
        clinical_context=clinical_context,
        risk_level=risk_level,
        top_k=top_k,
    )
    return {"query": query, "hits": hits}
