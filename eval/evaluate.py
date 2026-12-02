"""Benchmark evaluation script (TN1-TN5 metrics) on synthetic Lung CT cases."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch

from agents.critic import critic_node
from agents.graph import CaseState, build_graph, create_initial_state
from agents.writer import generate_draft_report
from rag.hybrid_retriever import HybridRetriever
from scripts.generate_sample_ct import generate_sample_ct
from vision.fibrosis_segmenter import segment_fibrosis_3d
from vision.nodule_detector import detect_nodules_3d
from vision.preprocess import preprocess_ct_volume


@dataclass(frozen=True)
class EvalCase:
    study_id: str
    kind: str  # normal | nodule_4a | nodule_4b | severe_fibrosis | injected_error
    clinical_context: str
    risk_level: str
    nodules: list[dict[str, Any]]
    fibrosis: dict[str, Any]
    expected_lung_rads: str | None
    inject_error: tuple[str, str] | None = None


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        study_id="EVAL-01-NORMAL",
        kind="normal",
        clinical_context="screening",
        risk_level="low",
        nodules=[],
        fibrosis={
            "percent_lung": 1.2,
            "by_lobe": {"RUL": 1.0, "RML": 1.1, "RLL": 1.4, "LUL": 1.0, "LLL": 1.5},
            "patterns": {"reticulation_honeycombing": 0.3, "ground_glass": 0.9},
        },
        expected_lung_rads="Category 1",
    ),
    EvalCase(
        study_id="EVAL-02-NODULE-4A",
        kind="nodule_4a",
        clinical_context="screening",
        risk_level="high",
        nodules=[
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
        fibrosis={
            "percent_lung": 4.5,
            "by_lobe": {"RUL": 3.0, "RML": 4.2, "RLL": 5.8, "LUL": 3.5, "LLL": 6.0},
            "patterns": {"reticulation_honeycombing": 1.5, "ground_glass": 3.0},
        },
        expected_lung_rads="Category 4A",
    ),
    EvalCase(
        study_id="EVAL-03-NODULE-4B",
        kind="nodule_4b",
        clinical_context="screening",
        risk_level="high",
        nodules=[
            {
                "id": 1,
                "center_mm": [95.0, 82.0, 180.0],
                "diameter_mm": 16.5,
                "volume_mm3": 2352.0,
                "density": "solid",
                "lobe": "LUL",
                "confidence": 0.95,
            }
        ],
        fibrosis={
            "percent_lung": 3.2,
            "by_lobe": {"RUL": 2.1, "RML": 2.5, "RLL": 4.0, "LUL": 3.4, "LLL": 4.0},
            "patterns": {"reticulation_honeycombing": 1.0, "ground_glass": 2.2},
        },
        expected_lung_rads="Category 4B",
    ),
    EvalCase(
        study_id="EVAL-04-SEVERE-ILD",
        kind="severe_fibrosis",
        clinical_context="unknown",
        risk_level="high",
        nodules=[],
        fibrosis={
            "percent_lung": 34.6,
            "by_lobe": {"RUL": 14.2, "RML": 22.0, "RLL": 52.4, "LUL": 16.8, "LLL": 49.5},
            "patterns": {"reticulation_honeycombing": 24.1, "ground_glass": 10.5},
        },
        expected_lung_rads=None,
    ),
    EvalCase(
        study_id="EVAL-05-ERR-NODULE",
        kind="injected_error",
        clinical_context="screening",
        risk_level="high",
        nodules=[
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
        fibrosis={
            "percent_lung": 18.4,
            "by_lobe": {"RUL": 6.1, "RML": 9.8, "RLL": 31.2, "LUL": 7.5, "LLL": 29.0},
            "patterns": {"reticulation_honeycombing": 12.7, "ground_glass": 5.7},
        },
        expected_lung_rads="Category 4A",
        inject_error=("8.2 mm", "12.5 mm"),
    ),
    EvalCase(
        study_id="EVAL-06-ERR-FIBROSIS",
        kind="injected_error",
        clinical_context="screening",
        risk_level="low",
        nodules=[
            {
                "id": 1,
                "center_mm": [108.0, 90.0, 195.0],
                "diameter_mm": 6.8,
                "volume_mm3": 165.0,
                "density": "solid",
                "lobe": "RML",
                "confidence": 0.87,
            }
        ],
        fibrosis={
            "percent_lung": 18.4,
            "by_lobe": {"RUL": 6.1, "RML": 9.8, "RLL": 31.2, "LUL": 7.5, "LLL": 29.0},
            "patterns": {"reticulation_honeycombing": 12.7, "ground_glass": 5.7},
        },
        expected_lung_rads="Category 3",
        inject_error=("18.4%", "29.5%"),
    ),
]


def _benchmark_vision_cuda() -> dict[str, Any]:
    """Run real SimpleITK + MONAI 3D AMP pipeline on synthetic sample CT and measure timing/VRAM."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sample_ct = generate_sample_ct(tmp_dir / "eval_sample.nii.gz")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        prep = preprocess_ct_volume("EVAL-VISION", sample_ct, output_dir=tmp_dir / "storage")
        ct_path = prep["paths"]["resampled_ct"]
        mask_path = prep["paths"]["lung_mask"]
        nod_out = detect_nodules_3d("EVAL-VISION", ct_path, mask_path, device=device)
        fib_out = segment_fibrosis_3d("EVAL-VISION", ct_path, mask_path, device=device)
        elapsed = time.perf_counter() - t0
        peak_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0
        )
    return {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vision_elapsed_sec": round(elapsed, 3),
        "peak_vram_mb": peak_mb,
        "detected_nodules": len(nod_out["nodules"]),
        "fibrosis_percent": fib_out["fibrosis"]["percent_lung"],
    }


def run_evaluation() -> dict[str, Any]:
    """Evaluate Critic error detection rate, Lung-RADS accuracy, and RTX 5060 latency."""
    with TemporaryDirectory() as tmp:
        retriever = HybridRetriever(qdrant_path=Path(tmp) / "qdrant_eval")
        try:
            lung_rads_total = 0
            lung_rads_correct = 0
            injected_total = 0
            injected_caught = 0
            clean_total = 0
            clean_passed = 0
            case_latencies: list[float] = []
            rows: list[dict[str, Any]] = []

            for case in EVAL_CASES:
                t0 = time.perf_counter()
                state: CaseState = create_initial_state(
                    case.study_id,
                    clinical_context=case.clinical_context,  # type: ignore[arg-type]
                    risk_level=case.risk_level,  # type: ignore[arg-type]
                )
                state["nodules"] = case.nodules
                state["fibrosis"] = case.fibrosis

                # Query RAG
                if case.nodules:
                    n = case.nodules[0]
                    q = f"{case.clinical_context} {n['density']} {n['lobe']} nodule {n['diameter_mm']} mm"
                elif case.fibrosis["percent_lung"] >= 10.0:
                    q = "fibrosis reticulation honeycombing RLL LLL ild ipf"
                else:
                    q = "screening negative category 1 lung-rads"

                hits = retriever.search(
                    query=q,
                    clinical_context=case.clinical_context,
                    risk_level=case.risk_level,
                    top_k=2,
                )
                state["guideline_hits"] = hits

                if case.expected_lung_rads is not None:
                    lung_rads_total += 1
                    top_section = hits[0]["section"] if hits else ""
                    matched = case.expected_lung_rads.lower() in top_section.lower()
                    if matched:
                        lung_rads_correct += 1
                else:
                    matched = True

                report = generate_draft_report(state)
                if case.inject_error is not None:
                    old_val, new_val = case.inject_error
                    report["markdown"] = report["markdown"].replace(old_val, new_val)
                    report["impression"] = report["impression"].replace(old_val, new_val)
                    state["draft_report"] = report
                    issues = critic_node(state)["critic_issues"]
                    injected_total += 1
                    if issues:
                        injected_caught += 1
                else:
                    state["draft_report"] = report
                    issues = critic_node(state)["critic_issues"]
                    clean_total += 1
                    if not issues:
                        clean_passed += 1

                elapsed = time.perf_counter() - t0
                case_latencies.append(elapsed)
                rows.append(
                    {
                        "study_id": case.study_id,
                        "kind": case.kind,
                        "top_guideline": hits[0]["section"] if hits else "-",
                        "lung_rads_ok": matched,
                        "critic_issues": len(issues),
                        "latency_ms": round(elapsed * 1000, 1),
                    }
                )
        finally:
            retriever.close()

    # Also measure full LangGraph e2e latency & real 3D CUDA Vision latency
    t_graph0 = time.perf_counter()
    graph = build_graph()
    graph.invoke(create_initial_state("EVAL-GRAPH-E2E", clinical_context="screening", risk_level="high"))
    graph_latency_sec = round(time.perf_counter() - t_graph0, 3)

    vision_bench = _benchmark_vision_cuda()

    summary = {
        "total_cases": len(EVAL_CASES),
        "critic_detection_rate": round(injected_caught / max(1, injected_total), 4),
        "critic_clean_pass_rate": round(clean_passed / max(1, clean_total), 4),
        "lung_rads_accuracy": round(lung_rads_correct / max(1, lung_rads_total), 4),
        "avg_agent_rag_latency_ms": round(1000.0 * sum(case_latencies) / max(1, len(case_latencies)), 2),
        "e2e_graph_latency_sec": graph_latency_sec,
        **vision_bench,
        "cases": rows,
    }
    return summary


def main() -> None:
    results = run_evaluation()
    print("=== LUNG-CT-AGENTS EVALUATION SUMMARY ===")
    print(f"Device: {results['device']} | Peak VRAM: {results['peak_vram_mb']} MB")
    print(f"Total Eval Cases: {results['total_cases']}")
    print(f"Critic Error Detection Rate: {results['critic_detection_rate'] * 100:.1f}%")
    print(f"Critic Clean Report Pass Rate: {results['critic_clean_pass_rate'] * 100:.1f}%")
    print(f"Lung-RADS Classification Accuracy: {results['lung_rads_accuracy'] * 100:.1f}%")
    print(f"Avg Agent+RAG Case Latency: {results['avg_agent_rag_latency_ms']} ms")
    print(f"End-to-End 3D Vision (CUDA) Latency: {results['vision_elapsed_sec']} s")
    print(f"End-to-End LangGraph Pipeline Latency: {results['e2e_graph_latency_sec']} s")
    print("\n--- Per-Case Breakdown ---")
    for row in results["cases"]:
        print(
            f"{row['study_id']:22s} | {row['kind']:15s} | "
            f"RAG={row['top_guideline'][:28]:28s} | ok={str(row['lung_rads_ok']):5s} | "
            f"issues={row['critic_issues']} | {row['latency_ms']} ms"
        )


if __name__ == "__main__":
    main()
