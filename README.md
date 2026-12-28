# rag-eval-guard

Offline-testable Retrieval-Augmented Generation (RAG) toolkit with an automated evaluation harness and guardrails (PII redaction and prompt-injection filtering) for public European energy and regulatory documents.

> **Status:** Early scaffold (`v0.1.0`). Modules are being built incrementally commit by commit.

## Planned Components

1. Markdown/text document loader and section-aware chunker
2. Hybrid retriever combining BM25 and semantic ranking via Reciprocal Rank Fusion (RRF)
3. Guardrails for PII redaction and prompt-injection filtering
4. Citation-grounded answer formatter
5. Automated retrieval and citation-grounding evaluator

All components are designed to run and pass tests completely offline without paid API keys.

## Local Development

```bash
python -m pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
pytest
```

## License

MIT
