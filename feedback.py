"""
Logs thumbs up/down feedback on answers to a JSONL file (append-only,
one line per event). Intended to grow into a real evaluation set built
from actual usage over time, rather than relying only on the synthetic
questions in eval_set.json — a "down" vote on a real question is a
much stronger signal about what to fix than a hand-written test case.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

FEEDBACK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feedback.jsonl")


def log_feedback(
    question: str,
    answer: str,
    retrieved_sources: list[str],
    rating: str,  # "up" or "down"
    comment: str | None = None,
    feedback_path: str = FEEDBACK_PATH,
) -> None:
    """Append one feedback event. Never raises on a write failure in a
    way that would interrupt the actual conversation — feedback is a
    nice-to-have, not something that should crash an answer the person
    already received."""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "retrieved_sources": retrieved_sources,
        "rating": rating,
        "comment": comment,
    }
    try:
        os.makedirs(os.path.dirname(feedback_path) or ".", exist_ok=True)
        with open(feedback_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass  # logging feedback should never break the actual chat flow


def load_feedback(feedback_path: str = FEEDBACK_PATH) -> list[dict]:
    """Returns [] if the file doesn't exist yet. Skips (rather than
    crashes on) any corrupt line — a partially-written entry from an
    interrupted write shouldn't take down the whole file."""
    if not os.path.isfile(feedback_path):
        return []
    entries = []
    with open(feedback_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


def feedback_summary(feedback_path: str = FEEDBACK_PATH) -> dict:
    entries = load_feedback(feedback_path)
    up = sum(1 for e in entries if e.get("rating") == "up")
    down = sum(1 for e in entries if e.get("rating") == "down")
    return {"total": len(entries), "up": up, "down": down}


def negative_feedback_as_eval_candidates(feedback_path: str = FEEDBACK_PATH) -> list[dict]:
    """
    Returns down-voted entries reshaped as candidate eval_set.json rows
    ({"question": ..., "expected_source": None}) — NOT auto-added to
    the real eval set, since expected_source has to be verified by a
    person (the retrieved sources on a bad answer are exactly the ones
    that were wrong), but this saves re-typing the question when you
    do add one manually.
    """
    entries = load_feedback(feedback_path)
    candidates = []
    for e in entries:
        if e.get("rating") == "down":
            candidates.append({
                "question": e.get("question", ""),
                "expected_source": None,  # fill in manually after checking what SHOULD have been retrieved
                "got_sources": e.get("retrieved_sources", []),
                "timestamp": e.get("timestamp", ""),
            })
    return candidates
