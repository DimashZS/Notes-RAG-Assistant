"""
Tests for index_manifest.py: the diff logic that drives incremental
indexing (only re-embed files that actually changed).
"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from index_manifest import compute_hash, load_manifest, save_manifest, diff_manifest


class TestComputeHash:
    def test_deterministic(self):
        assert compute_hash("hello world") == compute_hash("hello world")

    def test_content_sensitive(self):
        assert compute_hash("hello world") != compute_hash("hello world!")


class TestDiffManifest:
    def test_first_build_everything_is_new(self):
        new, deleted, unchanged = diff_manifest({}, {"a.txt": "h1", "b.txt": "h2"})
        assert new == ["a.txt", "b.txt"]
        assert deleted == []
        assert unchanged == []

    def test_no_changes_everything_unchanged(self):
        old = {"a.txt": "h1", "b.txt": "h2"}
        new, deleted, unchanged = diff_manifest(old, dict(old))
        assert new == []
        assert deleted == []
        assert unchanged == ["a.txt", "b.txt"]

    def test_mixed_edit_new_delete_unchanged(self):
        old = {"a.txt": "h1", "b.txt": "h2", "c.txt": "h3"}
        current = {"a.txt": "h1-EDITED", "b.txt": "h2", "d.txt": "h4"}
        new, deleted, unchanged = diff_manifest(old, current)
        assert new == ["a.txt", "d.txt"]
        assert deleted == ["c.txt"]
        assert unchanged == ["b.txt"]


class TestManifestPersistence:
    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "manifest.json")
            manifest = {"x.txt": "hash1", "y.txt": "hash2"}
            save_manifest(path, manifest)
            assert load_manifest(path) == manifest

    def test_missing_file_returns_empty_dict(self):
        with tempfile.TemporaryDirectory() as d:
            missing_path = os.path.join(d, "does-not-exist.json")
            assert load_manifest(missing_path) == {}
