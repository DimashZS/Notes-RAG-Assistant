"""
Loads config.yaml, falling back to hardcoded defaults for anything
missing or absent — so the project keeps working if config.yaml is
deleted, incomplete, or a key gets typo'd.

Other modules import from here to source their tunable constants, e.g.:
    from config import CONFIG
    TARGET_WORDS = CONFIG["chunking"]["target_words"]

This keeps every existing downstream import (e.g. `from rerank import
RERANK_THRESHOLD`) working unchanged — config.py only changes WHERE
each module's constant gets its value from, not what other files
import from that module.
"""

from __future__ import annotations

import os
import copy

try:
    import yaml
    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False

_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")

DEFAULTS: dict = {
    "chunking": {
        "target_words": 350,
        "overlap_words": 50,
        "min_chunk_words": 5,
    },
    "embedding": {
        "model_name": "all-MiniLM-L6-v2",
    },
    "retrieval": {
        "candidate_k": 20,
        "default_top_k": 5,
    },
    "rerank": {
        "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "threshold": 0.0,
        "min_k": 1,
        "max_k": 10,
    },
    "generation": {
        "model_name": "claude-sonnet-5",
    },
    "index": {
        "collection_name": "notes_collection",
        "batch_size": 256,
    },
    "chat": {
        "max_history_turns": 6,
    },
    "pricing": {
        "input_per_million": 2.00,
        "output_per_million": 10.00,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override into base, recursively for nested dicts. Values in
    override win; keys only in base are kept as-is."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | None = None) -> dict:
    """Load config.yaml and deep-merge it over DEFAULTS. Returns DEFAULTS
    unchanged if the file is missing, unreadable, or PyYAML isn't
    installed — config.py itself has no hard dependency on PyYAML being
    present, only the ability to READ a custom config does."""
    path = path or _CONFIG_PATH

    if not _YAML_AVAILABLE or not os.path.isfile(path):
        return copy.deepcopy(DEFAULTS)

    try:
        with open(path, "r", encoding="utf-8") as fh:
            user_config = yaml.safe_load(fh) or {}
    except Exception:
        return copy.deepcopy(DEFAULTS)

    return _deep_merge(DEFAULTS, user_config)


CONFIG = load_config()
