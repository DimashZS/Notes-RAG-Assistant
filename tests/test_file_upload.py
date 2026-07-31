"""Tests for notes_editor.py's file-upload support: save_uploaded_file
and unique_upload_filename, including the critical extension-preserving
collision case."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from notes_editor import save_uploaded_file, unique_upload_filename, SUPPORTED_UPLOAD_EXTENSIONS


class TestSaveUploadedFile:
    def test_basic_save(self, tmp_path):
        notes_dir = str(tmp_path)
        name = save_uploaded_file("Ch1 Introduction.pdf", b"%PDF-1.4 fake pdf bytes", notes_dir)
        assert name == "Ch1 Introduction.pdf"
        assert (tmp_path / name).is_file()

    def test_collision_preserves_extension_placement(self, tmp_path):
        notes_dir = str(tmp_path)
        save_uploaded_file("Ch1 Introduction.pdf", b"original content", notes_dir)
        name2 = save_uploaded_file("Ch1 Introduction.pdf", b"different content", notes_dir)
        assert name2 == "Ch1 Introduction-2.pdf"
        assert b"original content" in (tmp_path / "Ch1 Introduction.pdf").read_bytes()
        assert b"different content" in (tmp_path / name2).read_bytes()

    def test_unsupported_extension_rejected(self, tmp_path):
        notes_dir = str(tmp_path)
        with pytest.raises(ValueError):
            save_uploaded_file("malware.exe", b"some bytes", notes_dir)
        assert not (tmp_path / "malware.exe").exists()

    def test_empty_file_rejected(self, tmp_path):
        notes_dir = str(tmp_path)
        with pytest.raises(ValueError):
            save_uploaded_file("empty.txt", b"", notes_dir)

    def test_all_supported_extensions_work(self, tmp_path):
        notes_dir = str(tmp_path)
        for ext in sorted(SUPPORTED_UPLOAD_EXTENSIONS):
            name = save_uploaded_file(f"test{ext}", b"real content", notes_dir)
            assert name == f"test{ext}"

    def test_case_insensitive_extension_check(self, tmp_path):
        notes_dir = str(tmp_path)
        name = save_uploaded_file("Report.PDF", b"content", notes_dir)
        assert name == "Report.PDF"

    def test_creates_notes_dir_if_missing(self, tmp_path):
        fresh_dir = str(tmp_path / "brand-new")
        assert not os.path.isdir(fresh_dir)
        save_uploaded_file("note.txt", b"content", fresh_dir)
        assert os.path.isdir(fresh_dir)
