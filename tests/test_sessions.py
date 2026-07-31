"""
Tests for sessions.py: persistent chat storage, listing, search, and
the specific save→resume contract chat.py relies on (a resumed
session's history must be directly usable by condense_followup() and
build_chat_prompt() without any extra conversion).
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from sessions import (
    save_session,
    load_session,
    list_sessions,
    most_recent_session_id,
    search_sessions,
    history_to_messages,
    messages_to_history,
)


@pytest.fixture
def sessions_dir(tmp_path):
    return str(tmp_path / "chat_sessions")


class TestHistoryMessageConversion:
    def test_roundtrip(self):
        history = [("Q1", "A1"), ("Q2", "A2")]
        assert messages_to_history(history_to_messages(history)) == history

    def test_empty_history(self):
        assert history_to_messages([]) == []
        assert messages_to_history([]) == []


class TestSaveLoad:
    def test_roundtrip(self, sessions_dir):
        history = [("What tennis racket am I leaning toward?", "The Yonex VCORE 98.")]
        save_session("s1", history, {"call_count": 1}, sessions_dir=sessions_dir)
        loaded = load_session("s1", sessions_dir=sessions_dir)
        assert messages_to_history(loaded["messages"]) == history
        assert loaded["usage_summary"]["call_count"] == 1

    def test_missing_session_returns_none(self, sessions_dir):
        assert load_session("nope", sessions_dir=sessions_dir) is None

    def test_started_at_preserved_across_resaves(self, sessions_dir):
        save_session("s1", [("Q", "A")], sessions_dir=sessions_dir)
        first = load_session("s1", sessions_dir=sessions_dir)
        time.sleep(0.02)
        save_session("s1", [("Q", "A"), ("Q2", "A2")], sessions_dir=sessions_dir)
        second = load_session("s1", sessions_dir=sessions_dir)
        assert first["started_at"] == second["started_at"]
        assert first["last_updated"] != second["last_updated"]
        assert len(second["messages"]) == 4


class TestListSessions:
    def test_most_recent_first(self, sessions_dir):
        save_session("older", [("Q", "A")], sessions_dir=sessions_dir)
        time.sleep(0.02)
        save_session("newer", [("Q", "A")], sessions_dir=sessions_dir)
        ids = [s["session_id"] for s in list_sessions(sessions_dir=sessions_dir)]
        assert ids.index("newer") < ids.index("older")

    def test_metadata_correct(self, sessions_dir):
        save_session("s1", [("First question here", "An answer")], sessions_dir=sessions_dir)
        sessions = list_sessions(sessions_dir=sessions_dir)
        assert sessions[0]["first_question"] == "First question here"
        assert sessions[0]["message_count"] == 2

    def test_empty_dir_returns_empty_list(self, sessions_dir):
        assert list_sessions(sessions_dir=sessions_dir) == []

    def test_corrupt_file_skipped_not_crashed(self, sessions_dir):
        os.makedirs(sessions_dir, exist_ok=True)
        with open(os.path.join(sessions_dir, "bad.json"), "w") as f:
            f.write("{not valid[[[")
        save_session("good", [("Q", "A")], sessions_dir=sessions_dir)
        sessions = list_sessions(sessions_dir=sessions_dir)
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == "good"


class TestMostRecentSessionId:
    def test_returns_latest(self, sessions_dir):
        save_session("older", [("Q", "A")], sessions_dir=sessions_dir)
        time.sleep(0.02)
        save_session("newer", [("Q", "A")], sessions_dir=sessions_dir)
        assert most_recent_session_id(sessions_dir=sessions_dir) == "newer"

    def test_none_when_no_sessions(self, sessions_dir):
        assert most_recent_session_id(sessions_dir=sessions_dir) is None


class TestSearchSessions:
    def test_finds_matching_content(self, sessions_dir):
        save_session("tennis", [("What racket?", "The Yonex VCORE 98 is your pick.")], sessions_dir=sessions_dir)
        save_session("cooking", [("Pasta recipe?", "Boil water first.")], sessions_dir=sessions_dir)
        results = search_sessions("VCORE", sessions_dir=sessions_dir)
        assert len(results) == 1
        assert results[0]["session_id"] == "tennis"
        assert "VCORE" in results[0]["matching_snippet"]

    def test_case_insensitive(self, sessions_dir):
        save_session("s1", [("Q", "The Yonex VCORE 98.")], sessions_dir=sessions_dir)
        assert len(search_sessions("vcore", sessions_dir=sessions_dir)) == 1

    def test_no_match_returns_empty(self, sessions_dir):
        save_session("s1", [("Q", "A")], sessions_dir=sessions_dir)
        assert search_sessions("nonexistent-keyword-xyz", sessions_dir=sessions_dir) == []


class TestChatResumeContract:
    """The specific thing chat.py relies on: a resumed session's history
    must be immediately usable as input to condense_followup() and
    build_chat_prompt() — same shape as history built up live in a
    fresh session, no special-casing needed for the resumed case."""

    def test_resumed_history_has_correct_shape_for_condense_followup(self, sessions_dir):
        from chat import format_history

        original_history = [
            ("What tennis racket am I leaning toward?", "The Yonex VCORE 98."),
            ("What string tension should I use for it?", "50-60 lbs."),
        ]
        save_session("real-session", original_history, sessions_dir=sessions_dir)
        loaded = load_session("real-session", sessions_dir=sessions_dir)
        resumed_history = messages_to_history(loaded["messages"])

        assert resumed_history == original_history
        # format_history (used internally by condense_followup) must work
        # on this without any special handling
        formatted = format_history(resumed_history)
        assert "VCORE 98" in formatted
        assert "50-60 lbs" in formatted
