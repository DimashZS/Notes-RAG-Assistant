"""
Tests for chat.py: conversation history formatting and follow-up
question condensation, using a fake Anthropic client (no real API
calls).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chat import format_history, condense_followup


class FakeTextBlock:
    def __init__(self, text):
        self.text = text
        self.type = "text"


class FakeResponse:
    def __init__(self, text):
        self.content = [FakeTextBlock(text)]


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.messages = self
        self.last_prompt = None

    def create(self, **kwargs):
        self.last_prompt = kwargs["messages"][0]["content"]
        return FakeResponse(self.reply)


class AlwaysFailsClient:
    def __init__(self):
        self.messages = self

    def create(self, **kwargs):
        raise ConnectionError("simulated failure")


class ShouldNotBeCalledClient:
    def __init__(self):
        self.messages = self

    def create(self, **kwargs):
        raise AssertionError("should not call the API when there's no history")


class TestFormatHistory:
    def test_renders_question_answer_pairs(self):
        history = [("Q1", "A1"), ("Q2", "A2")]
        formatted = format_history(history)
        assert "Q1" in formatted and "A1" in formatted
        assert "Q2" in formatted and "A2" in formatted

    def test_respects_max_turns(self):
        history = [("Q1", "A1"), ("Q2", "A2"), ("Q3", "A3")]
        formatted = format_history(history, max_turns=2)
        assert "Q1" not in formatted
        assert "Q2" in formatted and "Q3" in formatted


class TestCondenseFollowup:
    def test_no_history_returns_question_unchanged_no_api_call(self):
        result = condense_followup("What tennis racket am I leaning toward?", [], ShouldNotBeCalledClient())
        assert result == "What tennis racket am I leaning toward?"

    def test_with_history_calls_api_and_returns_condensed_question(self):
        history = [("What tennis racket am I leaning toward?", "The Yonex VCORE 98.")]
        fake = FakeClient("What is the string tension for the Yonex VCORE 98?")
        result = condense_followup("What string tension should I use for it?", history, fake)
        assert result == "What is the string tension for the Yonex VCORE 98?"
        assert "VCORE 98" in fake.last_prompt

    def test_falls_back_to_raw_question_on_api_failure(self):
        result = condense_followup("what about it?", [("Q", "A")], AlwaysFailsClient())
        assert result == "what about it?"
