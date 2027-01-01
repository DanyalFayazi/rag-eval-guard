"""Offline citation-grounded answer formatter with abstention and guardrail integration."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_eval_guard.guardrails import filter_safe_chunks, guard_query, redact_pii
from rag_eval_guard.retrieval import HybridRetriever, RetrievalResult, tokenize

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "under",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

ABSTAIN_MESSAGE = "Insufficient grounded evidence in the indexed documents to answer this question."
BLOCKED_MESSAGE = "Request blocked by prompt-injection guardrail."


@dataclass(frozen=True)
class Citation:
    """Reference linking an inline `[index]` marker back to an exact source chunk."""

    index: int
    chunk_id: str
    source: str
    section: str
    excerpt: str


@dataclass(frozen=True)
class GroundedAnswer:
    """Structured citation-grounded answer with abstention and guardrail status."""

    query: str
    answer: str
    citations: tuple[Citation, ...]
    abstained: bool
    blocked_reason: str | None = None


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 1}


def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    return [part.strip() for part in SENTENCE_SPLIT_RE.split(normalized) if part.strip()]


def _score_sentence(sentence: str, query_terms: set[str], result_rank: int) -> tuple[int, float]:
    sent_terms = _content_tokens(sentence)
    if not sent_terms or not query_terms:
        return 0, 0.0
    overlap = len(query_terms & sent_terms)
    if overlap == 0:
        return 0, 0.0
    coverage = overlap / len(query_terms)
    rank_bonus = 1.0 / (10.0 + result_rank)
    return overlap, coverage + rank_bonus


def format_grounded_answer(
    query: str,
    results: list[RetrievalResult],
    max_sentences: int = 3,
    min_overlap_terms: int = 1,
    redact_output_pii: bool = True,
) -> GroundedAnswer:
    """Build a citation-grounded extractive answer from ranked retrieval results."""
    if max_sentences <= 0:
        raise ValueError("max_sentences must be a positive integer.")
    if min_overlap_terms <= 0:
        raise ValueError("min_overlap_terms must be a positive integer.")

    query_terms = _content_tokens(query)
    if not results or not query_terms:
        return GroundedAnswer(
            query=query,
            answer=ABSTAIN_MESSAGE,
            citations=(),
            abstained=True,
        )

    candidates: list[tuple[float, int, int, str, RetrievalResult]] = []
    seen_norm: set[str] = set()

    for rank, res in enumerate(results, start=1):
        for s_idx, sentence in enumerate(_split_sentences(res.chunk.text)):
            overlap, score = _score_sentence(sentence, query_terms, rank)
            if overlap < min_overlap_terms:
                continue
            norm_key = sentence.lower()
            if norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)
            candidates.append((score, rank, s_idx, sentence, res))

    if not candidates:
        return GroundedAnswer(
            query=query,
            answer=ABSTAIN_MESSAGE,
            citations=(),
            abstained=True,
        )

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    chosen = candidates[:max_sentences]
    # Restore natural reading order (chunk rank, then sentence order inside chunk).
    chosen.sort(key=lambda item: (item[1], item[2]))

    citation_index_by_chunk: dict[str, int] = {}
    citations: list[Citation] = []
    formatted_claims: list[str] = []

    for _, _, _, sentence, res in chosen:
        clean_sentence = redact_pii(sentence).redacted_text if redact_output_pii else sentence
        chunk = res.chunk
        if chunk.chunk_id not in citation_index_by_chunk:
            next_idx = len(citations) + 1
            citation_index_by_chunk[chunk.chunk_id] = next_idx
            citations.append(
                Citation(
                    index=next_idx,
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    section=chunk.section,
                    excerpt=clean_sentence,
                )
            )
        cite_idx = citation_index_by_chunk[chunk.chunk_id]
        formatted_claims.append(f"{clean_sentence} [{cite_idx}]")

    sources_block = "\n".join(
        f"[{c.index}] {c.source} — {c.section} ({c.chunk_id})" for c in citations
    )
    answer_text = f"{' '.join(formatted_claims)}\n\nSources:\n{sources_block}"
    return GroundedAnswer(
        query=query,
        answer=answer_text,
        citations=tuple(citations),
        abstained=False,
    )


def answer_with_guardrails(
    query: str,
    retriever: HybridRetriever,
    top_k: int = 3,
    max_sentences: int = 3,
    min_overlap_terms: int = 1,
    injection_threshold: float = 0.5,
) -> GroundedAnswer:
    """Run guarded end-to-end offline RAG: query guard -> hybrid retrieval -> chunk filter -> cited answer."""
    decision = guard_query(query, threshold=injection_threshold)
    if not decision.allowed:
        return GroundedAnswer(
            query=decision.sanitized_text,
            answer=BLOCKED_MESSAGE,
            citations=(),
            abstained=True,
            blocked_reason="prompt_injection",
        )

    raw_results = retriever.retrieve(decision.sanitized_text, top_k=top_k)
    safe_chunks, _ = filter_safe_chunks(
        [r.chunk for r in raw_results], threshold=injection_threshold
    )
    safe_ids = {c.chunk_id for c in safe_chunks}
    safe_results = [r for r in raw_results if r.chunk.chunk_id in safe_ids]

    return format_grounded_answer(
        query=decision.sanitized_text,
        results=safe_results,
        max_sentences=max_sentences,
        min_overlap_terms=min_overlap_terms,
    )
