"""Tests for bm25_store.py: tokenization and corpus save/load."""

import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bm25_store import tokenize, CorpusEntry, save_corpus, load_corpus, build_bm25


class TestTokenize:
    def test_lowercases_and_splits_alphanumeric(self):
        assert tokenize("Hello World 123") == ["hello", "world", "123"]

    def test_strips_punctuation(self):
        assert tokenize("LR(0) items, closure!") == ["lr", "0", "items", "closure"]

    def test_empty_string(self):
        assert tokenize("") == []


class TestCorpusPersistence:
    def test_save_and_load_roundtrip(self):
        entries = [
            CorpusEntry(id="a::0", text="alpha content", source_path="a.txt", chunk_index=0, heading=None),
            CorpusEntry(id="b::0", text="beta content", source_path="b.txt", chunk_index=0, heading="Section"),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "corpus.json")
            save_corpus(entries, path)
            loaded = load_corpus(path)
        assert len(loaded) == 2
        assert loaded[0].text == "alpha content"
        assert loaded[1].heading == "Section"

    def test_build_bm25_returns_working_index(self):
        # 3 docs, not 2 — BM25's IDF formula evaluates to exactly zero
        # when a term appears in precisely 50% of documents (a known,
        # documented property of the Robertson/Sparck-Jones formula,
        # not a bug), so a 2-doc 1-vs-1 split would be a degenerate test.
        entries = [
            CorpusEntry(id="a::0", text="apples and oranges are fruit", source_path="a.txt", chunk_index=0, heading=None),
            CorpusEntry(id="b::0", text="cars and trucks are vehicles", source_path="b.txt", chunk_index=0, heading=None),
            CorpusEntry(id="c::0", text="bicycles and motorcycles are also vehicles", source_path="c.txt", chunk_index=0, heading=None),
        ]
        bm25 = build_bm25(entries)
        scores = bm25.get_scores(tokenize("fruit"))
        assert scores[0] > scores[1]  # the fruit-related doc should score higher for "fruit"
        assert scores[0] > 0
