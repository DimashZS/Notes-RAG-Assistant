"""
Lets a person add a note directly by pasting/typing content into the
app, instead of only importing from Notion or manually dropping files
into notes/. Writes a real .md file, so it goes through the exact same
ingest -> chunk -> embed pipeline as any other note — no special-casing
downstream.

Kept separate from app.py so the filename/save logic is testable
without needing Streamlit or a browser.
"""

from __future__ import annotations

import os
import re


SUPPORTED_UPLOAD_EXTENSIONS = {".md", ".txt", ".rtf", ".pdf"}


def sanitize_note_filename(title: str, max_length: int = 80) -> str:
    """
    Turn a note title into a safe filesystem filename. Deliberately
    duplicates notion_sync.py's sanitize_filename() logic rather than
    importing it — this module should work standalone without pulling
    in the notion_client dependency just to save a note.
    """
    title = title.strip() or "Untitled Note"
    safe = re.sub(r'[^\w\s\-]', '', title, flags=re.UNICODE)
    safe = re.sub(r'\s+', ' ', safe).strip()
    if not safe:
        safe = "Untitled Note"
    return safe[:max_length]


def unique_note_filename(title: str, notes_dir: str) -> str:
    """
    Sanitize the title into a .md filename, and if it collides with an
    existing note already in notes_dir, append -2, -3, etc. rather than
    silently overwriting someone's existing content.
    """
    base = sanitize_note_filename(title)
    candidate = f"{base}.md"
    existing = set(os.listdir(notes_dir)) if os.path.isdir(notes_dir) else set()
    n = 2
    while candidate in existing:
        candidate = f"{base}-{n}.md"
        n += 1
    return candidate


def save_note(title: str, content: str, notes_dir: str) -> str:
    """
    Write content as a new .md file in notes_dir. Returns the filename
    actually used (may differ from a naive slug of `title` if there
    was a collision — see unique_note_filename).

    If the content doesn't already start with a Markdown heading, the
    title gets prepended as one — this matters because structure-aware
    chunking (chunker.py) splits on '#' headers, so a note with no
    heading at all just becomes one undifferentiated chunk, same as
    any other headerless note. Giving it a title heading for free means
    someone pasting a single paragraph still gets a sensible chunk
    label, without them needing to know that detail.

    Raises ValueError if content is empty — nothing useful to index.
    """
    if not content.strip():
        raise ValueError("Note content is empty — nothing to save.")

    os.makedirs(notes_dir, exist_ok=True)
    filename = unique_note_filename(title, notes_dir)
    path = os.path.join(notes_dir, filename)

    text = content.strip()
    if title.strip() and not text.lstrip().startswith("#"):
        text = f"# {title.strip()}\n\n{text}"

    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)

    return filename


def unique_upload_filename(original_name: str, notes_dir: str) -> str:
    """
    Like unique_note_filename, but preserves the file's real extension
    (a collision on 'notes.pdf' becomes 'notes-2.pdf', not
    'notes.pdf-2') since uploaded files aren't always .md.
    """
    base, ext = os.path.splitext(original_name)
    candidate = original_name
    existing = set(os.listdir(notes_dir)) if os.path.isdir(notes_dir) else set()
    n = 2
    while candidate in existing:
        candidate = f"{base}-{n}{ext}"
        n += 1
    return candidate


def save_uploaded_file(filename: str, file_bytes: bytes, notes_dir: str) -> str:
    """
    Write raw uploaded file bytes into notes_dir under a collision-safe
    filename, preserving the original extension. Only accepts
    extensions ingest.py already knows how to read (.md, .txt, .rtf,
    .pdf) — re-validated here (not just at the file-picker UI level)
    so this function is safe to call directly, including from tests,
    without depending on the browser's file-type filter having worked.

    Raises ValueError on an unsupported extension or empty content —
    same "don't silently create junk" principle as save_note().
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))}"
        )
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    os.makedirs(notes_dir, exist_ok=True)
    final_name = unique_upload_filename(filename, notes_dir)
    path = os.path.join(notes_dir, final_name)
    with open(path, "wb") as fh:
        fh.write(file_bytes)

    return final_name
