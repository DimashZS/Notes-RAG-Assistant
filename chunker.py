"""
Structure-aware, paragraph-aware text splitting with overlap.
No I/O, no embedding, no DB — testable in isolation.

Two-level strategy:
  1. Split on Markdown headers first (# / ## / ###), so a chunk never
     silently straddles two different topics just because they happened
     to land within the same 350-word window.
  2. Within each header section, apply the original word-count chunker
     with overlap, so long sections still get split sensibly and short
     ones don't get padded with unrelated neighbors.

Files with no headers (plain .txt, most PDF extractions) fall back to
treating the whole document as a single section — identical behavior
to the original chunker.

Based on Dense Passage Retrieval (Karpukhin et al., 2020) principles:
each passage should be a self-contained, topically coherent retrieval
unit, and overlap ensures no idea is lost right at a chunk boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from config import CONFIG


@dataclass
class Chunk:
    """A single chunk of text with its source metadata."""
    text: str
    source_path: str
    chunk_index: int
    heading: str | None = None  # e.g. "Compiler theory > LR(0) items"


_HEADER_RE = re.compile(r'^(#{1,6})\s+(.*)$', re.MULTILINE)

# Chunks with fewer real words than this carry no useful retrieval
# signal — e.g. a file whose first "paragraph" (isolated by a blank
# line) is just a bare chapter-number line like "CHAPTER 2". Emitting
# these wastes an embedding call and a retrieval slot for zero benefit,
# and can even rank ahead of real content by accident. Found via real
# RTF notes producing exactly this artifact.
MIN_CHUNK_WORDS = CONFIG["chunking"]["min_chunk_words"]


def split_into_paragraphs(text: str) -> list[str]:
    """Split raw text into paragraphs on blank-line boundaries."""
    raw_paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in raw_paragraphs if p.strip()]


def split_by_headers(text: str) -> list[tuple[str | None, str]]:
    """
    Split text into (heading_path, section_body) pairs on Markdown
    headers (#, ##, ### etc).

    heading_path is a breadcrumb like "Compiler theory > LR(0) items"
    built from the current heading stack at each point in the document.
    Text before the first header (or in files with no headers at all)
    gets heading_path=None.

    Returns:
        List of (heading_path, section_text) tuples, in document order.
        Sections with no body text are omitted.
    """
    matches = list(_HEADER_RE.finditer(text))
    if not matches:
        return [(None, text)] if text.strip() else []

    sections: list[tuple[str | None, str]] = []
    heading_stack: list[tuple[int, str]] = []  # (level, title)

    # Text before the first header, if any, has no heading context.
    preamble = text[:matches[0].start()].strip()
    if preamble:
        sections.append((None, preamble))

    for i, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()

        # Pop stack entries at the same or deeper level — a new "##"
        # replaces the previous "##", and any "###" beneath it.
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))
        heading_path = " > ".join(t for _, t in heading_stack)

        section_start = match.end()
        section_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[section_start:section_end].strip()

        if body:
            sections.append((heading_path, body))

    return sections


def _chunk_section(
    body: str,
    heading: str | None,
    source_path: str,
    start_index: int,
    target_words: int,
    overlap_words: int,
) -> list[Chunk]:
    """Word-count-chunk a single section's body text (original algorithm,
    now heading-tagged and continuing chunk_index from start_index)."""
    paragraphs = split_into_paragraphs(body)
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    chunk_index = start_index
    current_words: list[str] = []

    def _emit_chunk(words: list[str]) -> None:
        nonlocal chunk_index
        if not words:
            return
        text_out = ' '.join(words)
        if heading:
            text_out = f"[{heading}]\n{text_out}"
        chunks.append(Chunk(text_out, source_path, chunk_index, heading))
        chunk_index += 1

    for para in paragraphs:
        para_words = para.split()

        if len(para_words) > target_words:
            if current_words:
                _emit_chunk(current_words)
                current_words = []
            start = 0
            while start < len(para_words):
                end = min(start + target_words, len(para_words))
                _emit_chunk(para_words[start:end])
                if end >= len(para_words):
                    break
                start = end - overlap_words
            continue

        if current_words and len(current_words) + len(para_words) > target_words:
            _emit_chunk(current_words)
            if overlap_words > 0 and len(current_words) > overlap_words:
                current_words = current_words[-overlap_words:] + para_words
            else:
                current_words = para_words
        else:
            current_words.extend(para_words)

    if current_words:
        _emit_chunk(current_words)

    return chunks


def _content_word_count(chunk: Chunk) -> int:
    """Word count of a chunk's actual content, excluding the '[heading]'
    breadcrumb prefix line — without this, a near-empty section under a
    long heading path could slip past MIN_CHUNK_WORDS just because the
    heading text itself padded the count."""
    text = chunk.text
    if chunk.heading:
        prefix = f"[{chunk.heading}]\n"
        if text.startswith(prefix):
            text = text[len(prefix):]
    return len(text.split())


def chunk_text(
    text: str,
    source_path: str,
    target_words: int = CONFIG["chunking"]["target_words"],
    overlap_words: int = CONFIG["chunking"]["overlap_words"],
) -> list[Chunk]:
    """
    Split text into overlapping, topically-coherent chunks.

    Splits on Markdown headers first (so a chunk never straddles two
    topics), then applies word-count chunking with overlap within each
    section. Files with no headers behave exactly like the original
    single-pass chunker.

    Args:
        text: Raw plain text to split.
        source_path: Path to the source file (for metadata).
        target_words: Target maximum words per chunk.
        overlap_words: Word overlap between consecutive chunks.

    Returns:
        List of Chunk objects with contiguous, gap-free chunk_index
        values across the whole document.
    """
    sections = split_by_headers(text)
    if not sections:
        return []

    all_chunks: list[Chunk] = []
    next_index = 0
    for heading, body in sections:
        section_chunks = _chunk_section(
            body, heading, source_path, next_index, target_words, overlap_words
        )
        all_chunks.extend(section_chunks)
        next_index += len(section_chunks)

    # Drop chunking artifacts (near-empty chunks with no real signal),
    # then re-number so chunk_index stays contiguous and gap-free.
    # Filtering on CONTENT words only (excluding the heading prefix) —
    # otherwise a long heading path could pad a near-empty section past
    # the threshold.
    filtered = [c for c in all_chunks if _content_word_count(c) >= MIN_CHUNK_WORDS]
    for i, c in enumerate(filtered):
        c.chunk_index = i

    return filtered
