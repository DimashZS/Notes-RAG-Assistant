"""
Generates flashcards (front/back Q&A pairs) from a note's content via
the Anthropic API, and provides a pure state machine for reviewing
them — separated from app.py so both the generation-response parsing
and the review flow (show question -> reveal answer -> mark right/
wrong -> brief feedback -> next card) are testable without Streamlit
or a browser.
"""

from __future__ import annotations

import json
import re

from anthropic import Anthropic

FLASHCARD_MAX_TOKENS = 2048


def build_flashcard_prompt(source_title: str, content: str, count: int = 10) -> str:
    return (
        f"Generate exactly {count} flashcards to help someone memorize the key facts, "
        f"definitions, and concepts from the following notes titled \"{source_title}\".\n\n"
        "Each flashcard should test ONE specific, concrete fact — a definition, a specific "
        "number, a named concept, a cause-and-effect relationship, or similar. Prefer "
        "fill-in-the-blank phrasing for the front when it fits naturally (e.g. 'A rational "
        "agent is one that acts to achieve the ___.'), otherwise use a direct question. The "
        "back should be a short, precise answer — one sentence or a short phrase, not a "
        "paragraph.\n\n"
        "Respond with ONLY a JSON array, no other text, no markdown code fence, in exactly "
        'this format:\n[{"front": "...", "back": "..."}, ...]\n\n'
        f"NOTES CONTENT:\n{content}"
    )


def parse_flashcard_response(response_text: str) -> list[dict]:
    """
    Parses the JSON array out of a flashcard-generation response.
    Tolerant of the model wrapping the JSON in a markdown code fence
    despite being asked not to — common enough deviation that
    defensively stripping it is worth the extra lines. Returns []
    (not a crash) on anything unparseable, and silently drops any
    individual card missing a front or back rather than failing the
    whole batch over one bad entry.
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

    cards = []
    for item in data:
        if isinstance(item, dict) and "front" in item and "back" in item:
            front = str(item["front"]).strip()
            back = str(item["back"]).strip()
            if front and back:
                cards.append({"front": front, "back": back})
    return cards


def generate_flashcards(
    source_title: str,
    content: str,
    client: Anthropic,
    model: str,
    count: int = 10,
    tracker=None,
) -> list[dict]:
    """Calls the API once and returns the parsed card list (possibly
    empty on a malformed generation). If tracker is provided, records
    this call's usage same as any other API call in the app."""
    prompt = build_flashcard_prompt(source_title, content, count)
    response = client.messages.create(
        model=model,
        max_tokens=FLASHCARD_MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    if tracker is not None:
        tracker.record(response)
    text_blocks = [
        b.text for b in (response.content or [])
        if getattr(b, "type", None) == "text" and getattr(b, "text", None)
    ]
    response_text = text_blocks[0] if text_blocks else ""
    return parse_flashcard_response(response_text)


# --- Pure review state machine -------------------------------------------
#
# Stages: "front" (showing the question) -> "back" (showing the answer,
# waiting for a right/wrong judgment) -> "flash" (brief feedback message,
# e.g. "You'll get it next time!") -> back to "front" on the next card.
#
# Every function here takes a state dict and returns a NEW state dict
# (no mutation), so these are trivially testable and app.py just stores
# whatever they return in st.session_state.

def initial_review_state(deck_size: int) -> dict:
    return {
        "index": 0,
        "stage": "front",
        "correct": 0,
        "incorrect": 0,
        "deck_size": deck_size,
        "last_result": None,  # "right" | "wrong" | None — drives the flash message
    }


def reveal_answer(state: dict) -> dict:
    new_state = dict(state)
    new_state["stage"] = "back"
    return new_state


def record_answer(state: dict, correct: bool) -> dict:
    """Called when the person judges their own recall — increments the
    right/wrong tally and transitions to the brief 'flash' feedback stage."""
    new_state = dict(state)
    if correct:
        new_state["correct"] = state["correct"] + 1
        new_state["last_result"] = "right"
    else:
        new_state["incorrect"] = state["incorrect"] + 1
        new_state["last_result"] = "wrong"
    new_state["stage"] = "flash"
    return new_state


def continue_after_flash(state: dict) -> dict:
    """Advances to the next card (wrapping to 0 past the last card),
    resetting to the 'front' stage."""
    new_state = dict(state)
    new_state["index"] = (state["index"] + 1) % max(state["deck_size"], 1)
    new_state["stage"] = "front"
    new_state["last_result"] = None
    return new_state


def go_to_card(state: dict, new_index: int) -> dict:
    """Manual navigation (prev/next arrows) — does NOT touch the score,
    just moves the pointer and resets to the front of that card."""
    new_state = dict(state)
    new_state["index"] = max(0, min(new_index, state["deck_size"] - 1))
    new_state["stage"] = "front"
    new_state["last_result"] = None
    return new_state
