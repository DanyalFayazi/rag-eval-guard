"""Unit tests for Markdown/text document loading and section-aware chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_eval_guard.data import (
    Document,
    chunk_document,
    chunk_documents,
    load_document,
    load_documents,
)


def test_load_documents_filters_extensions_sorts_and_skips_empty(tmp_path: Path) -> None:
    (tmp_path / "b_notes.txt").write_text(
        "Plain text guidance on ENTSO-E feeds.\r\n", encoding="utf-8"
    )
    (tmp_path / "a_guide.md").write_text(
        "# Grid Policy\n\nDay-ahead auctions clear hourly.\n", encoding="utf-8"
    )
    (tmp_path / "empty.md").write_text("   \n\n  ", encoding="utf-8")
    (tmp_path / "ignored.json").write_text('{"skip": true}', encoding="utf-8")

    docs = load_documents(tmp_path)
    assert [d.source for d in docs] == ["a_guide.md", "b_notes.txt"]
    assert docs[0].title == "Grid Policy"
    assert docs[1].title == "b notes"
    assert "\r" not in docs[1].text


def test_load_document_and_directory_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.md")
    with pytest.raises(NotADirectoryError):
        load_documents(tmp_path / "no_such_dir")


def test_chunk_document_preserves_markdown_section_hierarchy() -> None:
    doc = Document(
        doc_id="eu_reg",
        source="eu_reg.md",
        title="EU Regulation",
        text=(
            "# EU Regulation\n\n"
            "## Market Coupling\n\n"
            "Single Day-Ahead Coupling matches cross-zonal orders.\n\n"
            "### Transparency\n\n"
            "ENTSO-E publishes load and generation forecasts.\n\n"
            "## AI Governance\n\n"
            "Electricity supply safety components are high-risk."
        ),
    )
    chunks = chunk_document(doc, max_chars=400, overlap_chars=40)
    assert len(chunks) == 3
    assert [c.section for c in chunks] == [
        "EU Regulation > Market Coupling",
        "EU Regulation > Market Coupling > Transparency",
        "EU Regulation > AI Governance",
    ]
    assert chunks[0].chunk_id == "eu_reg::chunk_000"
    assert "ENTSO-E" not in chunks[0].text
    assert all(0 <= c.start_char < c.end_char <= len(doc.text) for c in chunks)


def test_chunk_document_splits_long_section_with_overlap() -> None:
    para1 = (
        "Germany and Luxembourg operate within the shared DE-LU bidding zone for hourly auctions."
    )
    para2 = (
        "Transmission system operators coordinate balancing reserves to stabilize grid frequency."
    )
    para3 = "Automated forecasting pipelines must track outage schedules and renewable generation."
    doc = Document(
        doc_id="grid",
        source="grid.md",
        title="Grid Operations",
        text=f"# Grid Operations\n\n{para1}\n\n{para2}\n\n{para3}",
    )

    chunks = chunk_document(doc, max_chars=130, overlap_chars=25)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 130 for c in chunks)
    # Consecutive chunks inside the same section should carry overlapping tail words
    tail_words = chunks[0].text.split()[-2:]
    assert any(word in chunks[1].text for word in tail_words)


def test_chunk_document_validates_parameters() -> None:
    doc = Document(doc_id="d", source="d.txt", title="D", text="Sample body.")
    with pytest.raises(ValueError, match="max_chars"):
        chunk_document(doc, max_chars=0, overlap_chars=0)
    with pytest.raises(ValueError, match="overlap_chars"):
        chunk_document(doc, max_chars=100, overlap_chars=100)
    with pytest.raises(ValueError, match="overlap_chars"):
        chunk_document(doc, max_chars=100, overlap_chars=-5)


def test_sample_eu_energy_regulation_document_loads_and_chunks() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    docs = load_documents(repo_root / "data")
    assert len(docs) >= 1

    chunks = chunk_documents(docs, max_chars=350, overlap_chars=50)
    assert len(chunks) >= 4
    assert all(len(c.text) <= 350 for c in chunks)
    sections = {c.section for c in chunks}
    assert any("EU Regulation 2019/943" in s for s in sections)
    assert any("EU AI Act" in s for s in sections)
