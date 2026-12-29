"""Offline BM25, semantic vector, and Reciprocal Rank Fusion (RRF) hybrid retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from rag_eval_guard.data import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used consistently across indexing and queries."""
    return TOKEN_RE.findall(text.lower())


def _chunk_index_text(chunk: Chunk) -> str:
    return f"{chunk.section}\n{chunk.text}" if chunk.section else chunk.text


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class Embedder(Protocol):
    """Protocol for dense text embedders (pluggable for local or remote models)."""

    def embed(self, text: str) -> list[float]:
        """Convert text into a fixed-length dense vector."""
        ...


class HashedNgramEmbedder:
    """Deterministic offline dense embedder using signed word + char n-gram feature hashing."""

    def __init__(self, dim: int = 256, ngram_range: tuple[int, int] = (3, 4)) -> None:
        if dim <= 0:
            raise ValueError("dim must be a positive integer.")
        low, high = ngram_range
        if low <= 0 or high < low:
            raise ValueError("ngram_range must satisfy 0 < min_n <= max_n.")
        self.dim = dim
        self.ngram_range = ngram_range

    def _features(self, text: str) -> list[tuple[str, float]]:
        tokens = tokenize(text)
        feats: list[tuple[str, float]] = [(f"w:{tok}", 1.5) for tok in tokens]
        min_n, max_n = self.ngram_range
        for tok in tokens:
            if len(tok) < min_n:
                continue
            padded = f"<{tok}>"
            for n in range(min_n, max_n + 1):
                for idx in range(len(padded) - n + 1):
                    feats.append((f"c:{padded[idx : idx + n]}", 1.0))
        return feats

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feat, weight in self._features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, byteorder="big")
            bucket = raw % self.dim
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked retrieval hit with fused RRF score and per-retriever diagnostics."""

    chunk: Chunk
    score: float
    bm25_score: float
    semantic_score: float
    bm25_rank: int | None = None
    semantic_rank: int | None = None


class BM25Index:
    """Okapi BM25 lexical index over Chunk objects."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0.0:
            raise ValueError("k1 must be non-negative.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must lie in [0.0, 1.0].")

        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_freq: Counter[str] = Counter()

        for chunk in self.chunks:
            tokens = tokenize(_chunk_index_text(chunk))
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freq[term] += 1

        self._num_docs = len(self.chunks)
        self._avg_doc_len = sum(self._doc_lengths) / self._num_docs if self._num_docs > 0 else 0.0

    def _idf(self, term: str) -> float:
        df = self._doc_freq.get(term, 0)
        return math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))

    def score_all(self, query: str) -> list[float]:
        """Compute BM25 scores aligned with self.chunks."""
        if not self.chunks or self._avg_doc_len == 0.0:
            return [0.0] * len(self.chunks)
        query_terms = tokenize(query)
        if not query_terms:
            return [0.0] * len(self.chunks)

        scores: list[float] = []
        for tf, doc_len in zip(self._doc_term_freqs, self._doc_lengths, strict=True):
            total = 0.0
            norm_len = 1.0 - self.b + self.b * (doc_len / self._avg_doc_len)
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf(term)
                total += idf * (freq * (self.k1 + 1.0)) / (freq + self.k1 * norm_len)
            scores.append(total)
        return scores

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        scores = self.score_all(query)
        ranked = [(self.chunks[idx], score) for idx, score in enumerate(scores) if score > 0.0]
        ranked.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return ranked[:top_k]


class SemanticIndex:
    """Dense vector cosine-similarity index over Chunk objects."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        self.chunks = list(chunks)
        self.embedder: Embedder = embedder or HashedNgramEmbedder()
        self._vectors = [self.embedder.embed(_chunk_index_text(chunk)) for chunk in self.chunks]

    def score_all(self, query: str) -> list[float]:
        """Compute cosine similarities aligned with self.chunks."""
        if not self.chunks or not query.strip():
            return [0.0] * len(self.chunks)
        q_vec = self.embedder.embed(query)
        return [_cosine_similarity(q_vec, c_vec) for c_vec in self._vectors]

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        scores = self.score_all(query)
        ranked = [(self.chunks[idx], score) for idx, score in enumerate(scores) if score > 0.0]
        ranked.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return ranked[:top_k]


class HybridRetriever:
    """Combines BM25 and semantic rankings via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        semantic_weight: float = 1.0,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")
        if bm25_weight < 0.0 or semantic_weight < 0.0:
            raise ValueError("Retriever weights must be non-negative.")
        if bm25_weight == 0.0 and semantic_weight == 0.0:
            raise ValueError("At least one retriever weight must be positive.")

        self.chunks = list(chunks)
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight
        self.bm25 = BM25Index(self.chunks)
        self.semantic = SemanticIndex(self.chunks, embedder=embedder)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Return top_k chunks ranked by weighted Reciprocal Rank Fusion."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not self.chunks or not query.strip():
            return []

        bm25_scores = self.bm25.score_all(query)
        sem_scores = self.semantic.score_all(query)

        bm25_order = sorted(
            (i for i, s in enumerate(bm25_scores) if s > 0.0),
            key=lambda i: (-bm25_scores[i], self.chunks[i].chunk_id),
        )
        sem_order = sorted(
            (i for i, s in enumerate(sem_scores) if s > 0.0),
            key=lambda i: (-sem_scores[i], self.chunks[i].chunk_id),
        )

        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
        sem_ranks = {idx: rank for rank, idx in enumerate(sem_order, start=1)}
        candidate_indices = set(bm25_ranks) | set(sem_ranks)

        results: list[RetrievalResult] = []
        for idx in candidate_indices:
            b_rank = bm25_ranks.get(idx)
            s_rank = sem_ranks.get(idx)
            fused = 0.0
            if b_rank is not None:
                fused += self.bm25_weight / (self.rrf_k + b_rank)
            if s_rank is not None:
                fused += self.semantic_weight / (self.rrf_k + s_rank)

            results.append(
                RetrievalResult(
                    chunk=self.chunks[idx],
                    score=fused,
                    bm25_score=bm25_scores[idx],
                    semantic_score=sem_scores[idx],
                    bm25_rank=b_rank,
                    semantic_rank=s_rank,
                )
            )

        results.sort(key=lambda r: (-r.score, r.chunk.chunk_id))
        return results[:top_k]
