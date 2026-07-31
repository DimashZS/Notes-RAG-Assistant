"""
Keyword-based retrieval side of hybrid search.

Dense embeddings (all-MiniLM-L6-v2 via Chroma) are great at "the general
idea" but can under-rank a chunk that contains an exact technical term
if the surrounding prose doesn't reinforce it semantically — e.g. a
question containing the literal string "LR(0)" might not surface a
chunk about LR(0) items as strongly as pure keyword matching would.

BM25 (Karpukhin et al.'s DPR paper explicitly compares against it as
the classic sparse-retrieval baseline) is old-school term-frequency
matching and is excellent at exactly that case. We keep both and merge
them (see reciprocal_rank_fusion in query.py) rather than picking one.

We don't pickle the BM25Okapi object itself — pickle formats can break
across library versions. Instead we persist the raw corpus (chunk text
+ metadata) as JSON, and rebuild BM25Okapi from it at query time, which
is fast even for a few thousand chunks (no embedding involved, just
tokenizing and counting).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict

from rank_bm25 import BM25Okapi

CORPUS_FILENAME = "bm25_corpus.json"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class CorpusEntry:
    id: str
    text: str
    source_path: str
    chunk_index: int
    heading: str | None


def tokenize(text: str) -> list[str]:
    """Lowercase, alphanumeric-only tokenization. Deliberately simple —
    BM25 just needs consistent term matching, not linguistic accuracy."""
    return _TOKEN_RE.findall(text.lower())


def save_corpus(entries: list[CorpusEntry], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([asdict(e) for e in entries], fh, ensure_ascii=False)


def load_corpus(path: str) -> list[CorpusEntry]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [CorpusEntry(**item) for item in raw]


def build_bm25(entries: list[CorpusEntry]) -> BM25Okapi:
    tokenized_corpus = [tokenize(e.text) for e in entries]
    return BM25Okapi(tokenized_corpus)
