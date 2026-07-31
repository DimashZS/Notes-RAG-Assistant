"""Tests for notes_editor.py: saving notes typed/pasted directly in
the app, including the critical no-overwrite-on-collision guarantee."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from notes_editor import sanitize_note_filename, unique_note_filename, save_note


class TestSanitizeNoteFilename:
    def test_keeps_safe_characters(self):
        assert sanitize_note_filename("Backpropagation Notes") == "Backpropagation Notes"

    def test_strips_unsafe_characters(self):
        assert sanitize_note_filename("HSK 4: Prep & Notes!!") == "HSK 4 Prep Notes"

    def test_empty_title_falls_back(self):
        assert sanitize_note_filename("") == "Untitled Note"
        assert sanitize_note_filename("   ") == "Untitled Note"


class TestSaveNote:
    def test_basic_save_prepends_title_as_heading(self, tmp_path):
        notes_dir = str(tmp_path)
        filename = save_note("Backpropagation Notes", "The chain rule underlies backprop.", notes_dir)
        assert filename == "Backpropagation Notes.md"
        content = (tmp_path / filename).read_text()
        assert content.startswith("# Backpropagation Notes")
        assert "chain rule" in content

    def test_existing_heading_not_duplicated(self, tmp_path):
        notes_dir = str(tmp_path)
        filename = save_note("Ignored Title", "# My Own Heading\n\nContent here.", notes_dir)
        content = (tmp_path / filename).read_text()
        assert content.count("#") == 1
        assert content.startswith("# My Own Heading")

    def test_collision_gets_numeric_suffix_never_overwrites(self, tmp_path):
        notes_dir = str(tmp_path)
        f1 = save_note("Duplicate Title", "First version.", notes_dir)
        f2 = save_note("Duplicate Title", "Second version.", notes_dir)
        assert f1 == "Duplicate Title.md"
        assert f2 == "Duplicate Title-2.md"
        assert "First version" in (tmp_path / f1).read_text()
        assert "Second version" in (tmp_path / f2).read_text()

    def test_empty_content_raises_no_file_created(self, tmp_path):
        notes_dir = str(tmp_path)
        with pytest.raises(ValueError):
            save_note("Empty Note", "   ", notes_dir)
        assert not (tmp_path / "Empty Note.md").exists()

    def test_creates_notes_dir_if_missing(self, tmp_path):
        fresh_dir = str(tmp_path / "brand-new-notes-dir")
        assert not os.path.isdir(fresh_dir)
        save_note("First Note", "Some real content.", fresh_dir)
        assert os.path.isdir(fresh_dir)


class TestIntegrationWithChunker:
    """Confirms a note saved through this feature gets full structure-
    aware chunking, identical to any other .md note — no special
    handling needed downstream."""

    def test_saved_note_chunks_with_correct_headings(self, tmp_path):
        from ingest import load_file_texts
        from chunker import chunk_text

        notes_dir = str(tmp_path)
        save_note(
            "CPU Pipelining",
            "Pipelining overlaps instruction execution across stages.\n\n"
            "## Hazards\n\nData, control, and structural hazards reduce speedup.",
            notes_dir,
        )
        texts = load_file_texts(notes_dir)
        assert len(texts) == 1
        text = list(texts.values())[0]
        chunks = chunk_text(text, "CPU Pipelining.md")
        headings = {c.heading for c in chunks}
        assert "CPU Pipelining" in headings
        assert "CPU Pipelining > Hazards" in headings
