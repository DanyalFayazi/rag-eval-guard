"""Markdown and plain-text document loader with section-aware chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
DEFAULT_EXTENSIONS: tuple[str, ...] = (".md", ".txt")


@dataclass(frozen=True)
class Document:
    """Normalized source document loaded from disk."""

    doc_id: str
    source: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """Section-aware text chunk derived from a Document."""

    chunk_id: str
    doc_id: str
    source: str
    section: str
    text: str
    start_char: int
    end_char: int


def _normalize_text(raw: str) -> str:
    return raw.replace("\r\n", "\n").replace("\r", "\n").strip()


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            return match.group(2).strip()
    return fallback


def load_document(path: Path, base_dir: Path | None = None) -> Document:
    """Load a single Markdown or plain-text file into a normalized Document."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    text = _normalize_text(file_path.read_text(encoding="utf-8"))
    rel = file_path.relative_to(base_dir) if base_dir is not None else Path(file_path.name)
    source = rel.as_posix()
    doc_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", rel.with_suffix("").as_posix()).strip("_") or "doc"
    title = _extract_title(text, fallback=file_path.stem.replace("_", " ").replace("-", " "))
    return Document(doc_id=doc_id, source=source, title=title, text=text)


def load_documents(
    directory: Path,
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
) -> list[Document]:
    """Recursively load non-empty supported documents in deterministic path order."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Document directory not found: {root}")

    allowed = {ext.lower() for ext in extensions}
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    docs: list[Document] = []
    for file_path in files:
        doc = load_document(file_path, base_dir=root)
        if doc.text:
            docs.append(doc)
    return docs


def _split_sections(text: str, default_section: str) -> list[tuple[str, str, int]]:
    """Split text by Markdown headings, returning (section_path, body, start_char)."""
    lines = text.splitlines(keepends=True)
    heading_stack: list[tuple[int, str]] = []
    current_section = default_section
    buf: list[str] = []
    buf_start = 0
    cursor = 0
    sections: list[tuple[str, str, int]] = []

    def _flush() -> None:
        raw_body = "".join(buf)
        stripped = raw_body.strip()
        if stripped:
            leading_ws = len(raw_body) - len(raw_body.lstrip())
            sections.append((current_section, stripped, buf_start + leading_ws))

    for line in lines:
        match = HEADING_RE.match(line.strip())
        if match:
            _flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_section = " > ".join(h for _, h in heading_stack)
            buf = []
            buf_start = cursor + len(line)
        else:
            if not buf:
                buf_start = cursor
            buf.append(line)
        cursor += len(line)

    _flush()
    return sections


def _tail_overlap(text: str, overlap_chars: int) -> str:
    """Take up to overlap_chars from the tail of text aligned to a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    raw_start = len(text) - overlap_chars
    space_idx = text.find(" ", raw_start)
    if space_idx != -1 and space_idx + 1 < len(text):
        return text[space_idx + 1 :].strip()
    return text[raw_start:].strip()


def _slice_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a long text block into word-boundary pieces <= max_chars with overlap."""
    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            split_at = text.rfind(" ", start, end)
            if split_at > start:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        next_start = max(end - overlap_chars, start + 1)
        if next_start < length and next_start > start:
            space_after = text.find(" ", next_start, end)
            if space_after != -1 and space_after + 1 < end:
                next_start = space_after + 1
        start = next_start
    return pieces


def _chunk_section_body(body: str, max_chars: int, overlap_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []

    for para in paragraphs:
        if not current:
            if len(para) <= max_chars:
                current = [para]
            else:
                sliced = _slice_long_text(para, max_chars, overlap_chars)
                chunks.extend(sliced[:-1])
                current = [sliced[-1]]
            continue

        candidate = "\n\n".join([*current, para])
        if len(candidate) <= max_chars:
            current.append(para)
            continue

        prev_text = "\n\n".join(current)
        chunks.append(prev_text)
        overlap = _tail_overlap(prev_text, overlap_chars)
        seed = f"{overlap}\n\n{para}" if overlap else para
        if len(seed) <= max_chars:
            current = [seed]
        else:
            sliced = _slice_long_text(seed, max_chars, overlap_chars)
            chunks.extend(sliced[:-1])
            current = [sliced[-1]]

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_document(
    doc: Document,
    max_chars: int = 600,
    overlap_chars: int = 80,
) -> list[Chunk]:
    """Split a Document into section-aware Chunks respecting max_chars and overlap_chars."""
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")
    if not doc.text.strip():
        return []

    chunks: list[Chunk] = []
    chunk_index = 0
    for section_path, body, section_start in _split_sections(doc.text, default_section=doc.title):
        search_pos = section_start
        for piece in _chunk_section_body(body, max_chars=max_chars, overlap_chars=overlap_chars):
            anchor = piece[-min(40, len(piece)) :]
            found = doc.text.find(anchor, search_pos)
            if found != -1:
                end_char = found + len(anchor)
                start_char = max(section_start, end_char - len(piece))
                search_pos = max(search_pos, start_char)
            else:
                start_char = search_pos
                end_char = min(len(doc.text), start_char + len(piece))

            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::chunk_{chunk_index:03d}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    section=section_path,
                    text=piece,
                    start_char=start_char,
                    end_char=end_char,
                )
            )
            chunk_index += 1
    return chunks


def chunk_documents(
    docs: list[Document],
    max_chars: int = 600,
    overlap_chars: int = 80,
) -> list[Chunk]:
    """Chunk a sequence of Documents preserving document and section ordering."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, max_chars=max_chars, overlap_chars=overlap_chars))
    return all_chunks
