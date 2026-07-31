"""Tests for quiz.py: multiple-choice generation-response parsing
(including strict validation that drops a whole malformed question
rather than patching it) and the pure quiz-taking state machine."""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quiz import (
    build_quiz_prompt,
    parse_quiz_response,
    initial_quiz_state,
    select_answer,
    next_question,
)


VALID_QUESTION = {
    "question": "Which is part of organization, not architecture?",
    "hint": "Think implementation.",
    "options": [
        {"letter": "A", "text": "Addressing techniques", "correct": False, "explanation": "Architectural."},
        {"letter": "B", "text": "Number of bits", "correct": False, "explanation": "Architectural."},
        {"letter": "C", "text": "Control signals", "correct": True, "explanation": "Implementation detail."},
        {"letter": "D", "text": "Instruction set", "correct": False, "explanation": "Architectural."},
    ],
}


class TestBuildQuizPrompt:
    def test_includes_title_content_and_count(self):
        prompt = build_quiz_prompt("CHAPTER 1", "Some content.", count=8)
        assert "CHAPTER 1" in prompt and "Some content." in prompt and "exactly 8" in prompt


class TestParseQuizResponse:
    def test_clean_valid_question(self):
        questions = parse_quiz_response(json.dumps([VALID_QUESTION]))
        assert len(questions) == 1
        correct_opt = next(o for o in questions[0]["options"] if o["correct"])
        assert correct_opt["letter"] == "C"

    def test_markdown_code_fenced_json(self):
        fenced = f"```json\n{json.dumps([VALID_QUESTION])}\n```"
        assert len(parse_quiz_response(fenced)) == 1

    def test_zero_correct_answers_drops_whole_question(self):
        bad = json.loads(json.dumps(VALID_QUESTION))
        bad["options"][2]["correct"] = False  # was the only correct one
        assert parse_quiz_response(json.dumps([bad])) == []

    def test_two_correct_answers_drops_whole_question(self):
        bad = json.loads(json.dumps(VALID_QUESTION))
        bad["options"][0]["correct"] = True  # now two are correct
        assert parse_quiz_response(json.dumps([bad])) == []

    def test_wrong_option_count_drops_whole_question(self):
        bad = json.loads(json.dumps(VALID_QUESTION))
        bad["options"] = bad["options"][:3]
        assert parse_quiz_response(json.dumps([bad])) == []

    def test_one_malformed_question_does_not_break_others(self):
        broken = {"question": "broken", "options": [{"letter": "A"}]}
        mixed = json.dumps([broken, VALID_QUESTION])
        questions = parse_quiz_response(mixed)
        assert len(questions) == 1
        assert questions[0]["question"] == VALID_QUESTION["question"]

    def test_malformed_json_returns_empty(self):
        assert parse_quiz_response("not json[[[") == []

    def test_non_list_json_returns_empty(self):
        assert parse_quiz_response('{"not": "a list"}') == []


class TestQuizStateMachine:
    def test_full_realistic_session(self):
        state = initial_quiz_state(deck_size=3)
        assert state["stage"] == "question" and state["index"] == 0

        state = select_answer(state, letter="C", correct_letter="C")
        assert state["stage"] == "answered" and state["correct_count"] == 1 and state["answered_count"] == 1
        state = next_question(state)
        assert state["index"] == 1 and state["stage"] == "question"

        state = select_answer(state, letter="A", correct_letter="B")
        assert state["correct_count"] == 1 and state["answered_count"] == 2
        state = next_question(state)
        assert state["index"] == 2

        state = select_answer(state, letter="D", correct_letter="D")
        state = next_question(state)
        assert state["index"] == 0, "should wrap after the last question"
        assert state["correct_count"] == 2 and state["answered_count"] == 3

    def test_single_question_quiz_does_not_crash(self):
        state = initial_quiz_state(deck_size=1)
        state = select_answer(state, "A", "A")
        state = next_question(state)
        assert state["index"] == 0

    def test_state_transitions_are_pure(self):
        original = initial_quiz_state(deck_size=5)
        copy = dict(original)
        _ = select_answer(original, "A", "B")
        assert original == copy
