"""Hybrid RAG pipeline combining BM25 (rank_bm25), Dense Vector (Qdrant local), RRF, and clinical reranking."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from rank_bm25 import BM25Okapi

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_GUIDELINES_DIR = _PROJECT_ROOT / "data" / "guidelines"
_DEFAULT_QDRANT_PATH = Path(os.getenv("QDRANT_PATH", str(_PROJECT_ROOT / "data" / "qdrant_local")))
_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ỹ0-9_.-]+")
_SIZE_MM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*mm\b", re.IGNORECASE)
_PAGE_RE = re.compile(r"\(Trang\s*(\d+)\)", re.IGNORECASE)


@dataclass(frozen=True)
class GuidelineChunk:
    """Single structured guideline section chunk indexed by BM25 and Qdrant."""

    chunk_id: int
    source: str
    section: str
    page: int
    citation: str
    text: str


def tokenize_medical_text(text: str) -> list[str]:
    """Tokenize bilingual Vietnamese/English clinical text preserving size & category tokens."""
    lowered = text.lower()
    tokens = _TOKEN_RE.findall(lowered)
    # Strip trailing punctuation from tokens while keeping decimals like 8.2
    cleaned = [tok.strip(".,;:()[]{}") for tok in tokens]
    return [tok for tok in cleaned if tok]


class LocalHashEmbedder:
    """Deterministic 384-dim L2-normalized dense embedder for offline/fast local Qdrant indexing."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            vec = vectors[row_idx]
            tokens = tokenize_medical_text(text)
            for tok in tokens:
                idx = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16) % self.dim
                vec[idx] += 1.0
                if len(tok) >= 3:
                    for i in range(len(tok) - 2):
                        trigram = tok[i : i + 3]
                        t_idx = (
                            int(hashlib.blake2b(trigram.encode("utf-8"), digest_size=8).hexdigest(), 16) % self.dim
                        )
                        vec[t_idx] += 0.35
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
        return vectors


def _load_dense_embedder(embedding_model: str, allow_download: bool = False) -> tuple[Any, int, str]:
    """Load SentenceTransformer if cached locally (or download allowed), else LocalHashEmbedder."""
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            embedding_model,
            local_files_only=not allow_download,
        )
        dim = int(model.get_sentence_embedding_dimension() or 384)
        return model, dim, embedding_model
    except Exception:
        fallback = LocalHashEmbedder(dim=384)
        return fallback, 384, "local-hash-384"


def _encode_texts(embedder: Any, texts: list[str]) -> list[list[float]]:
    if isinstance(embedder, LocalHashEmbedder):
        arr = embedder.encode(texts)
    else:
        arr = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        arr = np.asarray(arr, dtype=np.float32)
    return arr.tolist()


def load_guideline_chunks(guidelines_dir: str | Path = _DEFAULT_GUIDELINES_DIR) -> list[GuidelineChunk]:
    """Parse Markdown/JSON clinical guideline files into structured chunks."""
    root = Path(guidelines_dir)
    if not root.exists():
        raise FileNotFoundError(f"Guidelines directory not found: {root}")

    chunks: list[GuidelineChunk] = []
    chunk_id = 0

    for md_path in sorted(root.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        source = md_path.stem.replace("_", " ").title()
        current_section = "Overview"
        current_page = 1
        buf: list[str] = []

        def _flush() -> None:
            nonlocal chunk_id
            body = " ".join(line.strip().lstrip("- ").strip() for line in buf if line.strip())
            if not body:
                return
            citation = f"[{source}, {current_section}, Trang {current_page}]"
            chunks.append(
                GuidelineChunk(
                    chunk_id=chunk_id,
                    source=source,
                    section=current_section,
                    page=current_page,
                    citation=citation,
                    text=body,
                )
            )
            chunk_id += 1

        for line in lines:
            if line.startswith("# "):
                header = line[2:].strip()
                source = header.split("—")[0].strip()
            elif line.startswith("## "):
                _flush()
                buf.clear()
                sec_raw = line[3:].strip()
                page_match = _PAGE_RE.search(sec_raw)
                current_page = int(page_match.group(1)) if page_match else 1
                current_section = _PAGE_RE.sub("", sec_raw).strip()
            else:
                buf.append(line)
        _flush()

    for json_path in sorted(root.glob("*.json")):
        records = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(records, list):
            for rec in records:
                source = str(rec.get("source", json_path.stem))
                section = str(rec.get("section", "General"))
                page = int(rec.get("page", 1))
                text = str(rec.get("text", "")).strip()
                if text:
                    chunks.append(
                        GuidelineChunk(
                            chunk_id=chunk_id,
                            source=source,
                            section=section,
                            page=page,
                            citation=str(rec.get("citation", f"[{source}, {section}, Trang {page}]")),
                            text=text,
                        )
                    )
                    chunk_id += 1

    return chunks


def _clinical_rerank_boost(
    chunk: GuidelineChunk,
    query: str,
    clinical_context: str,
    risk_level: str,
) -> float:
    """Domain-aware clinical reranking boost aligning guideline thresholds with query."""
    q_lower = query.lower()
    c_text = f"{chunk.source} {chunk.section} {chunk.text}".lower()
    boost = 0.0

    ctx = clinical_context.lower()
    if ctx == "screening" and "lung-rads" in c_text:
        boost += 0.25
    elif ctx == "incidental" and "fleischner" in c_text:
        boost += 0.25

    if risk_level.lower() in {"high", "low"} and risk_level.lower() in c_text:
        boost += 0.05

    # Match nodule diameter thresholds (Lung-RADS & Fleischner)
    diameters = [float(m.group(1)) for m in _SIZE_MM_RE.finditer(q_lower)]
    for d in diameters:
        if d < 6.0 and ("< 6 mm" in c_text or "category 2" in c_text):
            boost += 0.35
        elif 6.0 <= d < 8.0:
            if "category 3" in c_text and "new" not in q_lower:
                boost += 0.60
            elif "category 4a" in c_text and "new" not in q_lower:
                boost -= 0.25
        elif 8.0 <= d < 15.0 and ("category 4a" in c_text or "> 8 mm" in c_text or ">= 8 mm đến < 15 mm" in c_text):
            boost += 0.45
        elif d >= 15.0 and ("category 4b" in c_text or ">= 15 mm" in c_text):
            boost += 0.45

    if any(k in q_lower for k in ("fibrosis", "xơ phổi", "reticulation", "honeycombing", "ground_glass", "ild", "ipf")):
        if "ipf" in c_text or "xơ phổi" in c_text or "uip" in c_text:
            boost += 0.65 if "nodule" not in q_lower else 0.30

    if any(k in q_lower for k in ("solid", "đặc")) and "solid" in c_text:
        boost += 0.08
    if any(k in q_lower for k in ("part-solid", "bán đặc")) and "part-solid" in c_text:
        boost += 0.12
    if any(k in q_lower for k in ("ggn", "ground-glass", "kính mờ")) and ("ggn" in c_text or "kính mờ" in c_text):
        boost += 0.10

    return boost


class HybridRetriever:
    """Hybrid retriever combining BM25 + Qdrant local dense vectors + RRF + clinical reranker."""

    def __init__(
        self,
        guidelines_dir: str | Path = _DEFAULT_GUIDELINES_DIR,
        qdrant_path: str | Path = _DEFAULT_QDRANT_PATH,
        collection_name: str = "lung_ct_guidelines",
        embedding_model: str = "BAAI/bge-m3",
        allow_model_download: bool = False,
        rrf_k: int = 60,
    ) -> None:
        self.guidelines_dir = Path(guidelines_dir)
        self.qdrant_path = Path(qdrant_path)
        self.collection_name = collection_name
        self.rrf_k = rrf_k

        self.chunks = load_guideline_chunks(self.guidelines_dir)
        self._chunk_map = {chunk.chunk_id: chunk for chunk in self.chunks}

        tokenized_corpus = [
            tokenize_medical_text(f"{c.source} {c.section} {c.text}") for c in self.chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        self._embedder, self.vector_dim, self.embedding_backend = _load_dense_embedder(
            embedding_model, allow_download=allow_model_download
        )

        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self._qdrant = QdrantClient(path=str(self.qdrant_path))
        self._index_qdrant()

    def _index_qdrant(self) -> None:
        if self._qdrant.collection_exists(self.collection_name):
            self._qdrant.delete_collection(self.collection_name)

        self._qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=qdrant_models.VectorParams(
                size=self.vector_dim,
                distance=qdrant_models.Distance.COSINE,
            ),
        )
        if not self.chunks:
            return

        texts = [f"{c.source} | {c.section}\n{c.text}" for c in self.chunks]
        vectors = _encode_texts(self._embedder, texts)
        points = [
            qdrant_models.PointStruct(
                id=chunk.chunk_id,
                vector=vec,
                payload={
                    "source": chunk.source,
                    "section": chunk.section,
                    "page": chunk.page,
                    "citation": chunk.citation,
                    "text": chunk.text,
                },
            )
            for chunk, vec in zip(self.chunks, vectors)
        ]
        self._qdrant.upsert(collection_name=self.collection_name, points=points)

    def search(
        self,
        query: str,
        clinical_context: str = "unknown",
        risk_level: str = "unknown",
        top_k: int = 3,
        top_k_candidates: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieve and rerank guidelines using BM25 + Qdrant Dense + RRF."""
        if not self.chunks:
            return []

        enriched_query = " ".join(
            part for part in (query, clinical_context if clinical_context != "unknown" else "", risk_level if risk_level != "unknown" else "") if part
        )

        # 1. BM25 retrieval
        bm25_scores: dict[int, float] = {}
        bm25_ranks: dict[int, int] = {}
        if self._bm25 is not None:
            raw_scores = self._bm25.get_scores(tokenize_medical_text(enriched_query))
            ranked_bm25 = sorted(
                enumerate(raw_scores),
                key=lambda item: float(item[1]),
                reverse=True,
            )[:top_k_candidates]
            for rank_idx, (cid, score) in enumerate(ranked_bm25, start=1):
                bm25_scores[cid] = float(score)
                bm25_ranks[cid] = rank_idx

        # 2. Dense vector retrieval from Qdrant local
        query_vec = _encode_texts(self._embedder, [enriched_query])[0]
        dense_response = self._qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=min(top_k_candidates, len(self.chunks)),
            with_payload=True,
        )
        dense_scores: dict[int, float] = {}
        dense_ranks: dict[int, int] = {}
        for rank_idx, pt in enumerate(dense_response.points, start=1):
            cid = int(pt.id)
            dense_scores[cid] = float(pt.score)
            dense_ranks[cid] = rank_idx

        # 3. Reciprocal Rank Fusion + Clinical Reranking
        candidate_ids = set(bm25_ranks.keys()) | set(dense_ranks.keys())
        scored_results: list[tuple[float, float, GuidelineChunk]] = []
        for cid in candidate_ids:
            chunk = self._chunk_map[cid]
            rrf = 0.0
            if cid in bm25_ranks:
                rrf += 1.0 / (self.rrf_k + bm25_ranks[cid])
            if cid in dense_ranks:
                rrf += 1.0 / (self.rrf_k + dense_ranks[cid])
            rerank_boost = _clinical_rerank_boost(chunk, enriched_query, clinical_context, risk_level)
            final_score = rrf * 10.0 + rerank_boost
            scored_results.append((final_score, rrf, chunk))

        scored_results.sort(key=lambda item: item[0], reverse=True)

        hits: list[dict[str, Any]] = []
        for rank_idx, (final_score, rrf, chunk) in enumerate(scored_results[: max(1, top_k)], start=1):
            hits.append(
                {
                    "rank": rank_idx,
                    "source": chunk.source,
                    "section": chunk.section,
                    "page": chunk.page,
                    "citation": chunk.citation,
                    "excerpt": chunk.text,
                    "score": round(final_score, 4),
                    "rrf_score": round(rrf, 6),
                    "bm25_score": round(bm25_scores.get(chunk.chunk_id, 0.0), 4),
                    "dense_score": round(dense_scores.get(chunk.chunk_id, 0.0), 4),
                }
            )
        return hits

    def close(self) -> None:
        """Close underlying Qdrant client cleanly."""
        self._qdrant.close()


_RETRIEVER_CACHE: dict[tuple[str, str], HybridRetriever] = {}


def get_hybrid_retriever(
    guidelines_dir: str | Path = _DEFAULT_GUIDELINES_DIR,
    qdrant_path: str | Path = _DEFAULT_QDRANT_PATH,
    embedding_model: str = "BAAI/bge-m3",
    allow_model_download: bool = False,
) -> HybridRetriever:
    """Return a cached HybridRetriever instance to prevent Qdrant local lock contention."""
    key = (str(Path(guidelines_dir).resolve()), str(Path(qdrant_path).resolve()))
    retriever = _RETRIEVER_CACHE.get(key)
    if retriever is None:
        retriever = HybridRetriever(
            guidelines_dir=guidelines_dir,
            qdrant_path=qdrant_path,
            embedding_model=embedding_model,
            allow_model_download=allow_model_download,
        )
        _RETRIEVER_CACHE[key] = retriever
    return retriever
