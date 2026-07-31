"""
Walks notes/, reads .md / .txt / .rtf / .pdf files, extracts text, and
calls chunker.py. Runnable standalone to sanity-check chunking before
embeddings exist:

    python ingest.py
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import pdfplumber
from striprtf.striprtf import rtf_to_text

from chunker import Chunk, chunk_text

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

NOTES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes")
_TEXT_EXTENSIONS = {".md", ".txt"}

# Matches lines like "5. Four Basic Agent Types and Their Drawbacks" — a
# standalone short line starting with a number and period, followed by a
# Title-Case-ish phrase. This is how numbered section titles typically
# survive RTF extraction (auto-numbered LIST items lose their number
# during extraction, but literal typed numbering like "5. Section Name"
# does not) — found via a real case where a section title like this was
# the only signal marking a real topic boundary in an otherwise
# undifferentiated block of extracted text.
_RTF_PSEUDO_HEADER_RE = re.compile(r"^(\d{1,2})\.\s+([A-Z][A-Za-z0-9 ,.\-'&():]{2,70})$")


def read_text_file(path: str) -> str:
    """Read a plain-text/Markdown file, falling back across encodings
    since Notion exports and hand-written notes aren't always clean UTF-8."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=encoding) as fh:
                return fh.read()
        except UnicodeDecodeError:
            continue
    logger.warning("Could not decode %s — returning empty string", path)
    return ""


def read_rtf_file(path: str) -> str:
    """
    Extract plain text from an RTF file (common export from Apple
    Notes, TextEdit, Word).

    IMPORTANT: striprtf renders each RTF paragraph/bullet as a single
    '\\n', but chunker.py's paragraph splitter only recognizes blank-
    line ('\\n\\n') breaks. Without normalizing this, a multi-section
    RTF document with no blank lines between bullets (typical of dense
    note-taking) collapses into ONE giant paragraph internally. Once
    that exceeds target_words, chunker.py has no choice but to slice it
    by raw word position — with zero regard for section boundaries —
    which blends unrelated topics into the same chunk and dilutes
    retrieval relevance for anything covered mid-blend. Found via a
    real case: a chapter's "types of agent" section and its unrelated
    neighboring section ended up in the same chunk this way, and the
    resulting diluted embedding scored too low to surface for a direct
    question about exactly that content.

    Promoting every line break to a paragraph break lets the chunker
    work at the real semantic granularity of the source — one
    bullet/definition/line is one accumulable unit, not an arbitrary
    slice point.

    Note: this also detects numbered section-title lines (e.g. "5. Four
    Basic Agent Types") and promotes them to real Markdown headers, so
    structure-aware chunking CAN fire for RTF files that use this
    pattern — it's no longer strictly text-only chunking for RTF, but
    it also won't catch every possible heading style, just this one.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            raw = fh.read()
        text = rtf_to_text(raw)
        text = re.sub(r'\n(?!\n)', '\n\n', text)
        # Promote numbered section-title lines (e.g. "5. Four Basic Agent
        # Types and Their Drawbacks") to real Markdown headers, so
        # chunker.py's structure-aware header splitting can operate on
        # RTF section boundaries the same way it does for .md files.
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if _RTF_PSEUDO_HEADER_RE.match(line.strip()):
                lines[i] = f"## {line.strip()}"
        text = "\n".join(lines)
        return text.strip()
    except Exception as exc:
        logger.warning("Failed to read RTF %s — %s", path, exc)
        return ""


def read_pdf_file(path: str) -> str:
    """Extract text page by page with pdfplumber. Returns "" (with a
    warning) for scanned/image-only PDFs with no text layer, and for
    any PDF that fails to open — indexing should skip these, not crash."""
    try:
        with pdfplumber.open(path) as pdf:
            pages_text = [p.extract_text() for p in pdf.pages]
            full_text = "\n\n".join(t for t in pages_text if t).strip()
            if not full_text:
                logger.warning("Skipping image-only/scanned PDF (no text layer): %s", path)
            return full_text
    except Exception as exc:
        logger.warning("Failed to read PDF %s — %s", path, exc)
        return ""


def load_file_texts(notes_dir: str | None = None) -> dict[str, str]:
    """
    Walk notes_dir and extract text from every supported file, WITHOUT
    chunking yet. Returns {relative_source_path: extracted_text}.

    This is the granular building block incremental indexing needs:
    build_index.py hashes each value here to decide which files
    actually changed, before spending time chunking or embedding
    anything. load_all_chunks() below is just this + chunking, kept
    around for the simple "give me everything" case (e.g. this file's
    own preview mode).
    """
    if notes_dir is None:
        notes_dir = NOTES_DIR

    root = Path(notes_dir)
    if not root.is_dir():
        logger.error("Notes directory not found: %s", root)
        return {}

    texts: dict[str, str] = {}
    files_skipped = 0

    for dirpath, _, filenames in os.walk(root):
        for filename in sorted(filenames):
            file_path = os.path.join(dirpath, filename)
            ext = Path(filename).suffix.lower()

            if ext in _TEXT_EXTENSIONS:
                text = read_text_file(file_path)
            elif ext == ".rtf":
                text = read_rtf_file(file_path)
            elif ext == ".pdf":
                text = read_pdf_file(file_path)
            else:
                continue

            if not text.strip():
                files_skipped += 1
                continue

            rel_path = str(Path(file_path).relative_to(root))
            texts[rel_path] = text

    if files_skipped:
        logger.info("Skipped %d empty/unreadable file(s).", files_skipped)
    return texts


def load_all_chunks(notes_dir: str | None = None) -> list[Chunk]:
    """Walk notes_dir, read all supported files, and return every chunk.
    Simple full-scan API — for incremental indexing, use load_file_texts()
    directly so files can be hashed and diffed before chunking."""
    texts = load_file_texts(notes_dir)
    all_chunks: list[Chunk] = []
    for rel_path, text in texts.items():
        chunks = chunk_text(text, source_path=rel_path)
        all_chunks.extend(chunks)
        logger.info("  %s → %d chunk(s)", rel_path, len(chunks))

    logger.info("Done: %d file(s) processed, %d total chunk(s)", len(texts), len(all_chunks))
    return all_chunks


if __name__ == "__main__":
    chunks = load_all_chunks()
    if not chunks:
        print("No chunks produced. Make sure notes/ exists and contains .md, .txt, .rtf, or .pdf files.")
    else:
        preview_count = min(5, len(chunks))
        print(f"\n--- Preview of first {preview_count} chunk(s) ---\n")
        for c in chunks[:preview_count]:
            print(f"[{c.source_path}  chunk #{c.chunk_index}] ({len(c.text.split())} words)")
            print(c.text[:200] + ("…" if len(c.text) > 200 else ""))
            print("---\n")
