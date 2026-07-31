"""
Persistent storage for chat.py conversations. Each session is one JSON
file in sessions/, auto-saved after every turn (not just on exit), so
a crash or Ctrl+C never loses a conversation.

File format per session:
    {
        "session_id": "2026-07-29_14-32-01",
        "started_at": "2026-07-29T14:32:01",
        "last_updated": "2026-07-29T14:41:03",
        "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...],
        "usage_summary": {"call_count": 5, "input_tokens": ..., "output_tokens": ..., "total_cost_usd": ...}
    }

messages is stored as a flat list of {"role", "content"} dicts (not
(question, answer) tuples) since that's directly JSON-serializable and
maps cleanly to how chat.py's history list gets built/consumed.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime

SESSIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_sessions")


def new_session_id() -> str:
    """Filesystem-safe, sortable-by-name timestamp ID."""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def session_path(session_id: str, sessions_dir: str = SESSIONS_DIR) -> str:
    safe_id = re.sub(r"[^\w\-]", "_", session_id)  # defensive: sanitize before touching the filesystem
    return os.path.join(sessions_dir, f"{safe_id}.json")


def history_to_messages(history: list[tuple[str, str]]) -> list[dict]:
    """Convert chat.py's (question, answer) tuple list into flat
    {"role", "content"} dicts for JSON storage."""
    messages = []
    for question, answer in history:
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": answer})
    return messages


def messages_to_history(messages: list[dict]) -> list[tuple[str, str]]:
    """Convert stored {"role", "content"} dicts back into chat.py's
    (question, answer) tuple list. Pairs consecutive user/assistant
    messages; any trailing unpaired message (shouldn't normally happen)
    is dropped rather than crashing."""
    history = []
    for i in range(0, len(messages) - 1, 2):
        if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant":
            history.append((messages[i]["content"], messages[i + 1]["content"]))
    return history


def save_session(
    session_id: str,
    history: list[tuple[str, str]],
    usage_summary: dict | None = None,
    sessions_dir: str = SESSIONS_DIR,
) -> None:
    os.makedirs(sessions_dir, exist_ok=True)
    path = session_path(session_id, sessions_dir)

    started_at = datetime.now().isoformat()
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
            started_at = existing.get("started_at", started_at)
        except Exception:
            pass  # if the existing file is corrupt, just overwrite it cleanly

    data = {
        "session_id": session_id,
        "started_at": started_at,
        "last_updated": datetime.now().isoformat(),
        "messages": history_to_messages(history),
        "usage_summary": usage_summary or {},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def load_session(session_id: str, sessions_dir: str = SESSIONS_DIR) -> dict | None:
    path = session_path(session_id, sessions_dir)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def list_sessions(sessions_dir: str = SESSIONS_DIR) -> list[dict]:
    """
    Returns lightweight metadata for every saved session, most recent
    first: {session_id, started_at, last_updated, message_count,
    first_question}. Skips (and doesn't crash on) any corrupt file.
    """
    if not os.path.isdir(sessions_dir):
        return []

    summaries = []
    for filename in os.listdir(sessions_dir):
        if not filename.endswith(".json"):
            continue
        path = os.path.join(sessions_dir, filename)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue

        messages = data.get("messages", [])
        first_question = next((m["content"] for m in messages if m.get("role") == "user"), "")
        summaries.append({
            "session_id": data.get("session_id", filename[:-5]),
            "started_at": data.get("started_at", ""),
            "last_updated": data.get("last_updated", ""),
            "message_count": len(messages),
            "first_question": first_question,
        })

    summaries.sort(key=lambda s: s["last_updated"], reverse=True)
    return summaries


def most_recent_session_id(sessions_dir: str = SESSIONS_DIR) -> str | None:
    sessions = list_sessions(sessions_dir)
    return sessions[0]["session_id"] if sessions else None


def search_sessions(keyword: str, sessions_dir: str = SESSIONS_DIR) -> list[dict]:
    """
    Case-insensitive search across every saved session's message
    content. Returns [{session_id, last_updated, matching_snippet}] for
    every session with at least one match, most recent first.
    """
    if not os.path.isdir(sessions_dir):
        return []

    keyword_lower = keyword.lower()
    results = []
    for filename in os.listdir(sessions_dir):
        if not filename.endswith(".json"):
            continue
        path = os.path.join(sessions_dir, filename)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue

        for message in data.get("messages", []):
            content = message.get("content", "")
            if keyword_lower in content.lower():
                idx = content.lower().find(keyword_lower)
                start = max(0, idx - 40)
                end = min(len(content), idx + len(keyword) + 40)
                snippet = ("…" if start > 0 else "") + content[start:end] + ("…" if end < len(content) else "")
                results.append({
                    "session_id": data.get("session_id", filename[:-5]),
                    "last_updated": data.get("last_updated", ""),
                    "matching_snippet": snippet,
                })
                break  # one match per session is enough for a search result list

    results.sort(key=lambda r: r["last_updated"], reverse=True)
    return results
