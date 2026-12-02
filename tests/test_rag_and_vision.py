"""Tests for Hybrid RAG (BM25 + Qdrant + RRF) and real SimpleITK/MONAI Vision pipelines."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from mcp_server.server import call_mcp_tool_sync
from rag.hybrid_retriever import HybridRetriever
from scripts.generate_sample_ct import generate_sample_ct
from vision.fibrosis_segmenter import segment_fibrosis_3d
from vision.nodule_detector import detect_nodules_3d
from vision.preprocess import preprocess_ct_volume


def test_hybrid_rag_lung_rads_8_2_mm(tmp_path: Path) -> None:
    """Querying an 8.2 mm screening solid nodule must return Lung-RADS 4A as top hit."""
    retriever = HybridRetriever(qdrant_path=tmp_path / "qdrant_test")
    try:
        hits = retriever.search(
            query="screening solid RUL nodule 8.2 mm",
            clinical_context="screening",
            risk_level="high",
            top_k=3,
        )
        assert len(hits) == 3
        top = hits[0]
        assert top["source"] == "Lung-RADS v2022"
        assert "4A" in top["section"]
        assert top["score"] > 0
        assert "3 tháng" in top["excerpt"]

        incidental_hits = retriever.search(
            query="incidental solid nodule 8.2 mm",
            clinical_context="incidental",
            risk_level="high",
            top_k=2,
        )
        assert incidental_hits[0]["source"] == "Fleischner Society 2017"
        assert "> 8 mm" in incidental_hits[0]["section"]

        ipf_hits = retriever.search(
            query="fibrosis reticulation honeycombing RLL LLL 18.4%",
            clinical_context="unknown",
            top_k=2,
        )
        assert "IPF" in ipf_hits[0]["source"]
    finally:
        retriever.close()

    mcp_res = call_mcp_tool_sync(
        "search_guidelines",
        {
            "query": "screening solid RUL nodule 8.2 mm",
            "clinical_context": "screening",
            "risk_level": "high",
            "top_k": 3,
        },
    )
    assert mcp_res["hits"][0]["source"] == "Lung-RADS v2022"
    assert "4A" in mcp_res["hits"][0]["section"]


def test_preprocess_and_vision_inference_on_sample_ct_cuda(tmp_path: Path) -> None:
    """Verify SimpleITK preprocessing and MONAI 3D AMP inference on RTX 5060 without OOM."""
    sample_path = generate_sample_ct(tmp_path / "sample_ct.nii.gz")
    assert sample_path.is_file()

    prep = preprocess_ct_volume(
        study_id="SYNTH-001",
        input_path=sample_path,
        output_dir=tmp_path / "storage",
    )
    assert prep["spacing"] == [1.0, 1.0, 1.0]
    assert prep["lung_volume_ml"] > 0

    ct_1mm_path = Path(prep["paths"]["resampled_ct"])
    mask_path = Path(prep["paths"]["lung_mask"])
    assert ct_1mm_path.is_file()
    assert mask_path.is_file()

    ct_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(ct_1mm_path)))
    assert float(ct_arr.min()) >= -1000.0
    assert float(ct_arr.max()) <= 400.0

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    nodule_res = detect_nodules_3d(
        study_id="SYNTH-001",
        ct_path=ct_1mm_path,
        lung_mask_path=mask_path,
        device=device_str,
    )
    assert nodule_res["model_versions"] == {"nodule": "retinanet3d-monai-v1"}
    assert len(nodule_res["nodules"]) >= 1
    first_nodule = nodule_res["nodules"][0]
    assert 5.0 <= first_nodule["diameter_mm"] <= 15.0
    assert first_nodule["density"] == "solid"
    assert first_nodule["lobe"] == "RUL"

    fibrosis_res = segment_fibrosis_3d(
        study_id="SYNTH-001",
        ct_path=ct_1mm_path,
        lung_mask_path=mask_path,
        device=device_str,
    )
    fib = fibrosis_res["fibrosis"]
    assert fib["percent_lung"] > 0.0
    assert set(fib["by_lobe"].keys()) == {"RUL", "RML", "RLL", "LUL", "LLL"}
    assert fib["by_lobe"]["RLL"] > fib["by_lobe"]["RUL"]
    assert fib["patterns"]["ground_glass"] > 0.0
    assert fib["patterns"]["reticulation_honeycombing"] > 0.0

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        assert peak_gb < 6.0, f"Peak VRAM too high for 8GB RTX 5060: {peak_gb:.2f} GB"


def test_mcp_tools_execute_on_real_sample_ct(tmp_path: Path) -> None:
    """Verify MCP preprocess_ct -> detect_nodules -> segment_fibrosis end-to-end on .nii.gz."""
    sample_path = generate_sample_ct(tmp_path / "mcp_sample.nii.gz")
    try:
        prep = call_mcp_tool_sync(
            "preprocess_ct",
            {"study_id": "SYNTH-MCP", "input_path": str(sample_path)},
        )
        ct_path = prep["paths"]["resampled_ct"]
        mask_path = prep["paths"]["lung_mask"]
        assert Path(ct_path).is_file()
        assert Path(mask_path).is_file()

        nodules_out = call_mcp_tool_sync(
            "detect_nodules",
            {"study_id": "SYNTH-MCP", "ct_path": ct_path, "lung_mask_path": mask_path},
        )
        fibrosis_out = call_mcp_tool_sync(
            "segment_fibrosis",
            {"study_id": "SYNTH-MCP", "ct_path": ct_path, "lung_mask_path": mask_path},
        )
        assert len(nodules_out["nodules"]) >= 1
        assert fibrosis_out["fibrosis"]["percent_lung"] > 0.0
    finally:
        shutil.rmtree(Path("./data/storage/SYNTH-MCP"), ignore_errors=True)
