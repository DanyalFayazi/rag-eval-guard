"""Offline-testable RAG pipeline with automated evaluation and guardrails."""

from rag_eval_guard.data import (
    Chunk,
    Document,
    chunk_document,
    chunk_documents,
    load_document,
    load_documents,
)
from rag_eval_guard.generation import (
    Citation,
    GroundedAnswer,
    answer_with_guardrails,
    format_grounded_answer,
)
from rag_eval_guard.guardrails import (
    GuardDecision,
    InjectionCheckResult,
    InjectionFinding,
    PIIMatch,
    RedactionResult,
    check_prompt_injection,
    filter_safe_chunks,
    guard_query,
    redact_pii,
)
from rag_eval_guard.retrieval import (
    BM25Index,
    Embedder,
    HashedNgramEmbedder,
    HybridRetriever,
    RetrievalResult,
    SemanticIndex,
)

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "Chunk",
    "Citation",
    "Document",
    "Embedder",
    "GroundedAnswer",
    "GuardDecision",
    "HashedNgramEmbedder",
    "HybridRetriever",
    "InjectionCheckResult",
    "InjectionFinding",
    "PIIMatch",
    "RedactionResult",
    "RetrievalResult",
    "SemanticIndex",
    "__version__",
    "answer_with_guardrails",
    "check_prompt_injection",
    "chunk_document",
    "chunk_documents",
    "filter_safe_chunks",
    "format_grounded_answer",
    "guard_query",
    "load_document",
    "load_documents",
    "redact_pii",
]
