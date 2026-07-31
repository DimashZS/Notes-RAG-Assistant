"""
Generates multiple-choice quiz questions from a note's content, with a
per-option explanation (not just marking which one is correct — every
option gets a reason, shown regardless of what the person picked), and
a pure state machine for taking the quiz. Mirrors flashcards.py's
architecture: generation/parsing here, review-flow logic separated
into plain functions so it's testable without Streamlit.
"""

from __future__ import annotations

import json
import re

from anthropic import Anthropic

QUIZ_MAX_TOKENS = 4096


def build_quiz_prompt(source_title: str, content: str, count: int = 10) -> str:
    return (
        f"Generate exactly {count} multiple-choice quiz questions to test understanding of "
        f"the following notes titled \"{source_title}\".\n\n"
        "Each question must have exactly 4 options (A, B, C, D), exactly ONE of which is "
        "correct. For EVERY option — not just the correct one — write a brief one-sentence "
        "explanation of why it's right or wrong. This explanation is shown to the person "
        "regardless of which option they pick, so it needs to make sense standalone, not "
        "just as a reaction to their specific choice. Also write one short hint per question "
        "that nudges toward the right answer without giving it away outright.\n\n"
        "Respond with ONLY a JSON array, no other text, no markdown code fence, in exactly "
        "this format:\n"
        '[{"question": "...", "hint": "...", "options": ['
        '{"letter": "A", "text": "...", "correct": true, "explanation": "..."}, '
        '{"letter": "B", "text": "...", "correct": false, "explanation": "..."}, '
        '{"letter": "C", "text": "...", "correct": false, "explanation": "..."}, '
        '{"letter": "D", "text": "...", "correct": false, "explanation": "..."}]}]\n\n'
        f"NOTES CONTENT:\n{content}"
    )


def parse_quiz_response(response_text: str) -> list[dict]:
    """
    Parses the JSON array out of a quiz-generation response. Tolerant
    of a markdown code fence the same way flashcards.py is. Unlike
    flashcards (where a missing field just drops one card), a quiz
    question gets dropped ENTIRELY if it doesn't have exactly 4 valid
    options with exactly 1 marked correct — a broken multiple-choice
    question (0 or 2+ "correct" answers, a missing letter/explanation)
    isn't safe to silently patch, so the whole question is skipped
    rather than shown malformed.
    """
    text = response_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []

    if not isinstance(data, list):
        return []

    questions = []
    for item in data:
        if not isinstance(item, dict):
            continue
        question_text = item.get("question")
        options = item.get("options")
        hint = item.get("hint", "") or ""
        if not question_text or not isinstance(options, list) or len(options) != 4:
            continue

        valid_options = []
        correct_count = 0
        options_ok = True
        for opt in options:
            if not isinstance(opt, dict):
                options_ok = False
                break
            letter = opt.get("letter")
            text_ = opt.get("text")
            correct = opt.get("correct")
            explanation = opt.get("explanation", "") or ""
            if not letter or not text_ or not isinstance(correct, bool):
                options_ok = False
                break
            if correct:
                correct_count += 1
            valid_options.append({
                "letter": str(letter).strip(),
                "text": str(text_).strip(),
                "correct": correct,
                "explanation": str(explanation).strip(),
            })

        if options_ok and len(valid_options) == 4 and correct_count == 1:
            questions.append({
                "question": str(question_text).strip(),
                "hint": str(hint).strip(),
                "options": valid_options,
            })

    return questions


def generate_quiz(
    source_title: str,
    content: str,
    client: Anthropic,
    model: str,
    count: int = 10,
    tracker=None,
) -> list[dict]:
    prompt = build_quiz_prompt(source_title, content, count)
    response = client.messages.create(
        model=model,
        max_tokens=QUIZ_MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    if tracker is not None:
        tracker.record(response)
    text_blocks = [
        b.text for b in (response.content or [])
        if getattr(b, "type", None) == "text" and getattr(b, "text", None)
    ]
    response_text = text_blocks[0] if text_blocks else ""
    return parse_quiz_response(response_text)


# --- Pure quiz-taking state machine ---------------------------------------
#
# Stages: "question" (nothing picked yet, all 4 options clickable) ->
# "answered" (locked in, every option shows its explanation + correct/
# incorrect marker) -> "question" again on the next question.

def initial_quiz_state(deck_size: int) -> dict:
    return {
        "index": 0,
        "stage": "question",
        "selected_letter": None,
        "correct_count": 0,
        "answered_count": 0,
        "deck_size": deck_size,
    }


def select_answer(state: dict, letter: str, correct_letter: str) -> dict:
    """Locks in the person's choice for the current question."""
    new_state = dict(state)
    new_state["stage"] = "answered"
    new_state["selected_letter"] = letter
    new_state["answered_count"] = state["answered_count"] + 1
    if letter == correct_letter:
        new_state["correct_count"] = state["correct_count"] + 1
    return new_state


def next_question(state: dict) -> dict:
    """Advances to the next question (wrapping to 0 past the last one),
    resetting to the unanswered 'question' stage."""
    new_state = dict(state)
    new_state["index"] = (state["index"] + 1) % max(state["deck_size"], 1)
    new_state["stage"] = "question"
    new_state["selected_letter"] = None
    return new_state
