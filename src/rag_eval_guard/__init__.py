"""Offline-testable RAG pipeline with automated evaluation and guardrails."""

from rag_eval_guard.data import (
    Chunk,
    Document,
    chunk_document,
    chunk_documents,
    load_document,
    load_documents,
)

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "Document",
    "__version__",
    "chunk_document",
    "chunk_documents",
    "load_document",
    "load_documents",
]
