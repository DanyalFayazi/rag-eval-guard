"""Offline-testable RAG pipeline with automated evaluation and guardrails."""

from rag_eval_guard.data import (
    Chunk,
    Document,
    chunk_document,
    chunk_documents,
    load_document,
    load_documents,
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
    "Document",
    "Embedder",
    "HashedNgramEmbedder",
    "HybridRetriever",
    "RetrievalResult",
    "SemanticIndex",
    "__version__",
    "chunk_document",
    "chunk_documents",
    "load_document",
    "load_documents",
]
