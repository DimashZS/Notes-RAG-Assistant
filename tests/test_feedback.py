"""Tests for feedback.py: thumbs up/down logging, summaries, and
reshaping negative feedback into eval-set candidates."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from feedback import log_feedback, load_feedback, feedback_summary, negative_feedback_as_eval_candidates


@pytest.fixture
def feedback_path(tmp_path):
    return str(tmp_path / "feedback.jsonl")


class TestLogAndLoad:
    def test_roundtrip(self, feedback_path):
        log_feedback("What are the types of AI agent?", "Four types...",
                      ["CHAPTER 2 (AI).rtf"], "up", feedback_path=feedback_path)
        entries = load_feedback(feedback_path)
        assert len(entries) == 1
        assert entries[0]["rating"] == "up"
        assert entries[0]["question"] == "What are the types of AI agent?"

    def test_multiple_entries_append(self, feedback_path):
        log_feedback("Q1", "A1", ["a.rtf"], "up", feedback_path=feedback_path)
        log_feedback("Q2", "A2", ["b.rtf"], "down", comment="wrong chapter", feedback_path=feedback_path)
        entries = load_feedback(feedback_path)
        assert len(entries) == 2

    def test_missing_file_returns_empty(self, feedback_path):
        assert load_feedback(feedback_path) == []

    def test_corrupt_line_skipped(self, feedback_path):
        log_feedback("Q1", "A1", ["a.rtf"], "up", feedback_path=feedback_path)
        with open(feedback_path, "a") as f:
            f.write("not valid json[[[\n")
        log_feedback("Q2", "A2", ["b.rtf"], "up", feedback_path=feedback_path)
        entries = load_feedback(feedback_path)
        assert len(entries) == 2  # corrupt line skipped, both valid entries present


class TestFeedbackSummary:
    def test_counts_correctly(self, feedback_path):
        log_feedback("Q1", "A1", [], "up", feedback_path=feedback_path)
        log_feedback("Q2", "A2", [], "up", feedback_path=feedback_path)
        log_feedback("Q3", "A3", [], "down", feedback_path=feedback_path)
        summary = feedback_summary(feedback_path)
        assert summary == {"total": 3, "up": 2, "down": 1}

    def test_empty_when_no_feedback(self, feedback_path):
        assert feedback_summary(feedback_path) == {"total": 0, "up": 0, "down": 0}


class TestNegativeFeedbackAsEvalCandidates:
    def test_only_down_votes_included(self, feedback_path):
        log_feedback("Good question", "Good answer", ["a.rtf"], "up", feedback_path=feedback_path)
        log_feedback("Bad question", "Bad answer", ["wrong.rtf"], "down", feedback_path=feedback_path)
        candidates = negative_feedback_as_eval_candidates(feedback_path)
        assert len(candidates) == 1
        assert candidates[0]["question"] == "Bad question"
        assert candidates[0]["expected_source"] is None
        assert candidates[0]["got_sources"] == ["wrong.rtf"]
