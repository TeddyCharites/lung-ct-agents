"""Initial setup and environment verification tests for lung-ct-agents."""

import importlib
from pathlib import Path
from typing import get_type_hints

import yaml
from dotenv import dotenv_values
from langgraph.graph import StateGraph

from agents.graph import CaseState, create_initial_state

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_project_directories_and_packages_exist() -> None:
    """Verify required directories and Python packages are present and importable."""
    expected_dirs = [
        "data",
        "configs",
        "vision",
        "vision/preprocess",
        "vision/nodule_detection",
        "vision/fibrosis_seg",
        "rag",
        "mcp_server",
        "agents",
        "agents/prompts",
        "api",
        "ui",
        "eval",
        "tests",
    ]
    for rel_dir in expected_dirs:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"

    expected_packages = [
        "configs",
        "vision",
        "vision.preprocess",
        "vision.nodule_detection",
        "vision.fibrosis_seg",
        "rag",
        "mcp_server",
        "agents",
        "agents.prompts",
        "api",
        "ui",
        "eval",
        "tests",
    ]
    for pkg in expected_packages:
        assert importlib.import_module(pkg) is not None


def test_env_files_and_gitignore() -> None:
    """Verify .env.example, .env, and .gitignore contain required entries."""
    required_keys = {
        "LLM_PROVIDER": "gemini",
        "GOOGLE_API_KEY": "your_api_key_here",
        "OPENAI_API_KEY": "",
        "DATABASE_URL": "sqlite:///./data/lung_ct.db",
        "STORAGE_DIR": "./data/storage",
        "QDRANT_PATH": "./data/qdrant_local",
        "DEVICE": "cuda",
    }
    for filename in (".env.example", ".env"):
        env_path = PROJECT_ROOT / filename
        assert env_path.is_file(), f"Missing {filename}"
        parsed = dotenv_values(env_path)
        for key, expected_val in required_keys.items():
            assert key in parsed, f"Missing {key} in {filename}"
            if filename == ".env" and key == "GOOGLE_API_KEY":
                assert parsed[key]
            else:
                assert parsed[key] == expected_val

    gitignore_path = PROJECT_ROOT / ".gitignore"
    assert gitignore_path.is_file()
    gitignore_lines = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for entry in (
        ".venv/",
        ".env",
        "data/raw/",
        "data/storage/",
        "data/qdrant_local/",
        "__pycache__/",
    ):
        assert entry in gitignore_lines, f"Missing {entry} in .gitignore"


def test_default_yaml_rtx5060_optimization() -> None:
    """Verify configs/default.yaml enables AMP and batch_size=1 for 8GB VRAM."""
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    assert config_path.is_file()

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert cfg["hardware"]["device"] == "cuda"
    assert cfg["hardware"]["amp"] is True
    assert cfg["hardware"]["batch_size"] == 1
    assert cfg["hardware"]["empty_cache_between_steps"] is True

    assert cfg["vision"]["amp"] is True
    assert cfg["vision"]["batch_size"] == 1
    assert cfg["vision"]["max_patch_size"] == [128, 128, 64]
    assert cfg["vision"]["nodule_detection"]["amp"] is True
    assert cfg["vision"]["nodule_detection"]["batch_size"] == 1
    assert cfg["vision"]["fibrosis_seg"]["amp"] is True
    assert cfg["vision"]["fibrosis_seg"]["batch_size"] == 1


def test_case_state_schema_and_langgraph() -> None:
    """Verify CaseState fields match README spec and integrate with LangGraph."""
    expected_fields = {
        "study_id",
        "clinical_context",
        "risk_level",
        "task",
        "question",
        "preprocess",
        "nodules",
        "fibrosis",
        "guideline_hits",
        "draft_report",
        "critic_issues",
        "revision_count",
        "status",
    }
    hints = get_type_hints(CaseState)
    assert set(hints.keys()) == expected_fields

    state = create_initial_state("CT-000123", clinical_context="screening", risk_level="high")
    assert set(state.keys()) == expected_fields
    assert state["study_id"] == "CT-000123"
    assert state["status"] == "processing"
    assert state["revision_count"] == 0
    assert state["nodules"] == []
    assert state["critic_issues"] == []

    graph = StateGraph(CaseState)
    assert graph is not None


def test_core_dependencies_importable() -> None:
    """Verify core ML, agent, RAG, and API packages can be imported in .venv."""
    for module_name in (
        "torch",
        "monai",
        "SimpleITK",
        "pydicom",
        "langgraph",
        "qdrant_client",
        "rank_bm25",
        "fastapi",
        "pydantic",
        "yaml",
    ):
        assert importlib.import_module(module_name) is not None
