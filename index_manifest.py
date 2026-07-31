"""
Incremental indexing: tracks a hash of each source file's extracted
text between runs, so build_index.py can skip re-embedding files that
haven't changed instead of re-embedding your entire notes folder every
time you add one new file.

Embedding is the expensive step (a neural network forward pass per
chunk); chunking and hashing are cheap (pure string processing). So the
strategy is: always re-chunk everything (cheap), but only re-embed
chunks belonging to files whose hash actually changed (expensive, so
worth skipping when possible).
"""

from __future__ import annotations

import hashlib
import json

MANIFEST_FILENAME = "index_manifest.json"


def compute_hash(text: str) -> str:
    """SHA-256 of the extracted text. Hashing the extracted TEXT rather
    than the raw file bytes means a PDF re-saved with different metadata
    but identical content won't trigger an unnecessary re-embed."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_manifest(path: str) -> dict[str, str]:
    """Returns {} if no manifest exists yet (first-ever build)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}


def save_manifest(path: str, manifest: dict[str, str]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)


def diff_manifest(
    old: dict[str, str], current: dict[str, str]
) -> tuple[list[str], list[str], list[str]]:
    """
    Compare old and current {path: hash} maps.

    Returns:
        (new_or_changed, deleted, unchanged) — all sorted lists of paths.
        new_or_changed: files that are new, or whose content hash differs.
        deleted: files present in the old manifest but not anymore.
        unchanged: files whose hash is identical — safe to skip re-embedding.
    """
    old_paths = set(old.keys())
    current_paths = set(current.keys())

    new_or_changed = sorted(
        p for p in current_paths
        if p not in old or old[p] != current[p]
    )
    deleted = sorted(old_paths - current_paths)
    unchanged = sorted(
        p for p in current_paths
        if p in old and old[p] == current[p]
    )

    return new_or_changed, deleted, unchanged
