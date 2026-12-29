"""Unit tests for BM25, semantic vector, and RRF hybrid retrieval."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from rag_eval_guard.data import Chunk, chunk_documents, load_documents
from rag_eval_guard.retrieval import (
    BM25Index,
    HashedNgramEmbedder,
    HybridRetriever,
    SemanticIndex,
)


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="doc::chunk_000",
            doc_id="doc",
            source="eu.md",
            section="Market Coupling",
            text="Germany and Luxembourg form the DE-LU bidding zone under Single Day-Ahead Coupling.",
            start_char=0,
            end_char=84,
        ),
        Chunk(
            chunk_id="doc::chunk_001",
            doc_id="doc",
            source="eu.md",
            section="Transparency",
            text="ENTSO-E publishes fundamental generation, load, and transmission outage datasets.",
            start_char=85,
            end_char=166,
        ),
        Chunk(
            chunk_id="doc::chunk_002",
            doc_id="doc",
            source="eu.md",
            section="EU AI Act",
            text="Safety components operating critical electricity supply are high-risk AI systems.",
            start_char=167,
            end_char=249,
        ),
    ]


def test_bm25_ranks_exact_lexical_match_first_and_handles_empty() -> None:
    chunks = _sample_chunks()
    index = BM25Index(chunks)

    hits = index.search("DE-LU bidding zone SDAC", top_k=2)
    assert hits
    assert hits[0][0].chunk_id == "doc::chunk_000"
    assert hits[0][1] > 0.0

    assert index.search("   ", top_k=3) == []
    assert BM25Index([]).search("electricity", top_k=3) == []


def test_hashed_ngram_embedder_is_deterministic_normalized_and_fuzzy() -> None:
    embedder = HashedNgramEmbedder(dim=128)
    v1 = embedder.embed("electricity transparency forecasts")
    v2 = embedder.embed("electricity transparency forecasts")
    assert v1 == v2
    assert len(v1) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)

    sem = SemanticIndex(_sample_chunks(), embedder=embedder)
    # Morphological variants ("transparent", "generating", "outages") without exact BM25 matches
    hits = sem.search("transparent generating outages", top_k=2)
    assert hits
    assert hits[0][0].chunk_id == "doc::chunk_001"


class _StubEmbedder:
    """Controlled embedder to verify Reciprocal Rank Fusion math deterministically."""

    def embed(self, text: str) -> list[float]:
        low = text.lower()
        if "query" in low:
            return [1.0, 0.0, 0.0]
        if "high-risk" in low:
            return [0.95, 0.05, 0.0]
        if "entso-e" in low:
            return [0.85, 0.15, 0.0]
        return [0.10, 0.90, 0.0]


def test_hybrid_retriever_fuses_bm25_and_semantic_with_rrf() -> None:
    chunks = _sample_chunks()
    retriever = HybridRetriever(chunks, embedder=_StubEmbedder(), rrf_k=60)

    # BM25 prefers chunk_001 ("ENTSO-E") at rank 1; semantic puts chunk_002 rank 1 and chunk_001 rank 2.
    # Chunk_001 appears in both lists so its RRF score beats semantic-only chunk_002.
    results = retriever.retrieve("query ENTSO-E outages", top_k=3)
    assert results[0].chunk.chunk_id == "doc::chunk_001"
    assert results[0].bm25_rank == 1
    assert results[0].semantic_rank == 2
    expected_score = 1.0 / (60 + 1) + 1.0 / (60 + 2)
    assert math.isclose(results[0].score, expected_score, rel_tol=1e-9)


def test_retrieval_parameter_validation() -> None:
    chunks = _sample_chunks()
    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(chunks, rrf_k=0)
    with pytest.raises(ValueError, match="weights"):
        HybridRetriever(chunks, bm25_weight=-1.0)
    with pytest.raises(ValueError, match="positive"):
        HybridRetriever(chunks, bm25_weight=0.0, semantic_weight=0.0)

    retriever = HybridRetriever(chunks)
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("electricity", top_k=0)
    assert retriever.retrieve("", top_k=3) == []


def test_hybrid_retriever_end_to_end_on_eu_energy_sample_corpus() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    docs = load_documents(repo_root / "data")
    chunks = chunk_documents(docs, max_chars=350, overlap_chars=50)
    retriever = HybridRetriever(chunks)

    ai_hits = retriever.retrieve(
        "EU AI Act Annex III high-risk electricity infrastructure", top_k=2
    )
    assert ai_hits
    assert "EU AI Act" in ai_hits[0].chunk.section

    grid_hits = retriever.retrieve("DE-LU bidding zone Single Day-Ahead Coupling", top_k=2)
    assert grid_hits
    assert "EU Regulation 2019/943" in grid_hits[0].chunk.section
