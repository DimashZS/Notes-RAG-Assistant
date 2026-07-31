"""Tests for flashcards.py: generation-response parsing (including
adversarial/malformed model output) and the pure review state machine,
walked through a realistic multi-card session."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flashcards import (
    build_flashcard_prompt,
    parse_flashcard_response,
    initial_review_state,
    reveal_answer,
    record_answer,
    continue_after_flash,
    go_to_card,
)


class TestBuildFlashcardPrompt:
    def test_includes_title_content_and_count(self):
        prompt = build_flashcard_prompt("CHAPTER 2", "Some real note content.", count=15)
        assert "CHAPTER 2" in prompt
        assert "Some real note content." in prompt
        assert "exactly 15" in prompt


class TestParseFlashcardResponse:
    def test_clean_json(self):
        clean = '[{"front": "What is a rational agent?", "back": "One that maximizes expected performance."}]'
        cards = parse_flashcard_response(clean)
        assert len(cards) == 1
        assert cards[0]["front"] == "What is a rational agent?"

    def test_markdown_code_fenced_json_still_parses(self):
        fenced = '```json\n[{"front": "Q1", "back": "A1"}, {"front": "Q2", "back": "A2"}]\n```'
        cards = parse_flashcard_response(fenced)
        assert len(cards) == 2

    def test_malformed_json_returns_empty_not_crash(self):
        assert parse_flashcard_response("not json at all[[[") == []

    def test_cards_missing_front_or_back_dropped(self):
        mixed = ('[{"front": "Q1", "back": "A1"}, {"front": "no back"}, '
                 '{"back": "orphan"}, {"front": "Q3", "back": "A3"}]')
        cards = parse_flashcard_response(mixed)
        assert len(cards) == 2
        assert [c["front"] for c in cards] == ["Q1", "Q3"]

    def test_non_list_json_returns_empty(self):
        assert parse_flashcard_response('{"not": "a list"}') == []


class TestReviewStateMachine:
    def test_full_realistic_session_mixed_results(self):
        state = initial_review_state(deck_size=3)
        assert state["index"] == 0 and state["stage"] == "front"

        # Card 1: correct
        state = reveal_answer(state)
        assert state["stage"] == "back"
        state = record_answer(state, correct=True)
        assert state["stage"] == "flash" and state["last_result"] == "right" and state["correct"] == 1
        state = continue_after_flash(state)
        assert state["index"] == 1 and state["stage"] == "front"

        # Card 2: wrong
        state = reveal_answer(state)
        state = record_answer(state, correct=False)
        assert state["last_result"] == "wrong" and state["incorrect"] == 1
        state = continue_after_flash(state)
        assert state["index"] == 2

        # Card 3: correct, then wraps
        state = reveal_answer(state)
        state = record_answer(state, correct=True)
        state = continue_after_flash(state)
        assert state["index"] == 0, "should wrap back to the first card after the last one"
        assert state["correct"] == 2 and state["incorrect"] == 1

    def test_manual_navigation_does_not_affect_score(self):
        state = initial_review_state(deck_size=5)
        state = reveal_answer(state)
        state = record_answer(state, correct=True)
        assert state["correct"] == 1
        state = go_to_card(state, new_index=3)
        assert state["index"] == 3
        assert state["stage"] == "front"
        assert state["correct"] == 1

    def test_go_to_card_clamps_to_valid_range(self):
        state = initial_review_state(deck_size=4)
        state = go_to_card(state, new_index=-5)
        assert state["index"] == 0
        state = go_to_card(state, new_index=999)
        assert state["index"] == 3

    def test_single_card_deck_does_not_crash(self):
        state = initial_review_state(deck_size=1)
        state = reveal_answer(state)
        state = record_answer(state, correct=True)
        state = continue_after_flash(state)
        assert state["index"] == 0

    def test_state_transitions_are_pure_no_mutation(self):
        original = initial_review_state(deck_size=3)
        original_copy = dict(original)
        _ = reveal_answer(original)
        assert original == original_copy
