"""
Tests for rerank.py: score-based selection logic (fixed-k and
query-dependent-k / threshold-based). These test the SELECTION logic
directly with pre-scored fake candidates — no real cross-encoder model
is loaded, keeping these tests fast and network-free.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rerank import select_top_k, select_by_threshold, rerank, rerank_adaptive
import rerank as rerank_module


def make_scored(scores):
    return [{"id": f"c{i}", "text": f"text{i}", "rerank_score": s} for i, s in enumerate(scores)]


class TestSelectTopK:
    def test_returns_exact_count(self):
        scored = make_scored([5, 4, 3, 2, 1])
        result = select_top_k(scored, top_k=3)
        assert len(result) == 3
        assert [r["rerank_score"] for r in result] == [5, 4, 3]

    def test_fewer_candidates_than_k_returns_all(self):
        scored = make_scored([5, 4])
        assert len(select_top_k(scored, top_k=5)) == 2


class TestSelectByThreshold:
    def test_narrow_question_returns_only_clearly_relevant(self):
        scored = make_scored([8.6, -1.2, -3.5, -5.0, -9.8])
        result = select_by_threshold(scored, threshold=0.0, min_k=1, max_k=10)
        assert len(result) == 1
        assert result[0]["rerank_score"] == 8.6

    def test_broad_question_returns_more_than_fixed_five(self):
        scored = make_scored([7.5, 6.2, 5.8, 4.0, 3.3, 2.1, 0.5, -1.0, -2.0, -3.0])
        result = select_by_threshold(scored, threshold=0.0, min_k=1, max_k=10)
        assert len(result) == 7

    def test_nothing_relevant_falls_back_to_min_k(self):
        scored = make_scored([-1.0, -2.0, -3.0, -4.0])
        result = select_by_threshold(scored, threshold=0.0, min_k=1, max_k=10)
        assert len(result) == 1
        assert result[0]["rerank_score"] == -1.0

    def test_max_k_cap_enforced(self):
        scored = make_scored([10 - i * 0.1 for i in range(15)])
        result = select_by_threshold(scored, threshold=0.0, min_k=1, max_k=10)
        assert len(result) == 10
        assert result[0]["rerank_score"] == 10.0

    def test_missing_rerank_score_falls_back_gracefully(self):
        no_scores = [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}]
        result = select_by_threshold(no_scores, threshold=0.0, min_k=1, max_k=10)
        assert result == no_scores[:10]

    def test_empty_input_returns_empty(self):
        assert select_by_threshold([], threshold=0.0, min_k=1, max_k=10) == []


class TestRerankFixedKBackwardCompat:
    def test_sorts_and_truncates_correctly(self, monkeypatch):
        class FakeCrossEncoder:
            def predict(self, pairs):
                return [float(len(pairs) - i) for i in range(len(pairs))]

        monkeypatch.setattr(rerank_module, "_cross_encoder", FakeCrossEncoder())
        candidates = [{"id": f"c{i}", "text": f"text{i}"} for i in range(8)]
        result = rerank("question", candidates, top_k=5)
        assert len(result) == 5
        assert result[0]["id"] == "c0"
        assert all("rerank_score" in r for r in result)

    def test_empty_candidates_returns_empty(self):
        assert rerank("q", [], top_k=5) == []


class TestRerankAdaptive:
    def test_produces_different_count_than_fixed_k(self, monkeypatch):
        class FakeCrossEncoder:
            def predict(self, pairs):
                return [8.0, 7.0, 6.0, 5.0, -4.0, -3.0, -2.0, -1.0]

        monkeypatch.setattr(rerank_module, "_cross_encoder", FakeCrossEncoder())
        candidates = [{"id": f"c{i}", "text": f"text{i}"} for i in range(8)]
        adaptive_result = rerank_adaptive("q", candidates, threshold=0.0, min_k=1, max_k=10)
        assert len(adaptive_result) == 4  # only the 4 positive scores clear threshold=0.0
