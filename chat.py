"""
Interactive multi-turn chat over your notes. Unlike query.py (one
question, one answer, exit), this keeps a running conversation so you
can ask follow-ups like "what about the second one?" and have them
resolve correctly.

    export ANTHROPIC_API_KEY=sk-ant-...
    python chat.py                    # start a new session
    python chat.py --resume           # resume your most recent session
    python chat.py --resume-id 2026-07-29_14-32-01   # resume a specific one

Type 'exit' or 'quit' to leave. Type 'sources' after any answer to see
the detailed retrieved-sources breakdown for the last question (kept
out of the main flow by default so the conversation doesn't get noisy).

Every turn is auto-saved to chat_sessions/ as it happens — not just on
exit — so a crash or Ctrl+C never loses a conversation. Use 'sessions'
to list past conversations, 'search <keyword>' to find one by content.

THE CORE PROBLEM multi-turn RAG has to solve: a raw follow-up like
"what about the second one?" is useless as a RETRIEVAL query — embed
that sentence alone and it matches nothing meaningfully, because all
the actual content ("second one" referring to what?) lives in the
prior turn, not in this message. The fix is query condensation: before
retrieval, a small LLM call rewrites the follow-up into a standalone
question using the conversation history, THEN that standalone version
gets embedded and searched. The ORIGINAL follow-up (not the rewritten
one) is what actually gets shown to the generation step, since the
generation model has the full history and handles it naturally.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from anthropic import Anthropic

from query import (
    retrieve,
    rerank,
    rerank_adaptive,
    call_claude_with_retry,
    validate_citations,
    RESPONSE_RULES,
    EMBEDDING_MODEL_NAME,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    CANDIDATE_K,
    DEFAULT_TOP_K,
    GENERATION_MODEL,
)
from rerank import score_candidates, select_by_threshold, RERANK_THRESHOLD, MIN_K, MAX_K
from verify import verify_answer
from config import CONFIG
from usage import UsageTracker
from sessions import (
    new_session_id,
    save_session,
    load_session,
    list_sessions,
    most_recent_session_id,
    search_sessions,
    messages_to_history,
)

MAX_HISTORY_TURNS = CONFIG["chat"]["max_history_turns"]  # how many prior (question, answer) pairs stay in the prompt
EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit"}


def format_history(history: list[tuple[str, str]], max_turns: int = MAX_HISTORY_TURNS) -> str:
    """Render the last max_turns (question, answer) pairs as plain text."""
    recent = history[-max_turns:]
    return "\n\n".join(f"User: {q}\nAssistant: {a}" for q, a in recent)


def condense_followup(
    question: str,
    history: list[tuple[str, str]],
    client: Anthropic,
    model: str = GENERATION_MODEL,
    tracker=None,
) -> str:
    """
    Rewrite a possibly-context-dependent follow-up into a standalone
    question, using conversation history. Returns the question
    unchanged if there's no history yet (first turn) or if the model
    call fails — a condensation failure should degrade to "use the raw
    question" rather than crash the whole turn.
    """
    if not history:
        return question

    history_text = format_history(history)
    prompt = (
        "Given this conversation history and a new follow-up question, rewrite the "
        "follow-up as a fully standalone question that makes sense with NO prior "
        "context. Preserve the original intent and scope exactly — don't add or "
        "remove information, just resolve pronouns/references (like 'it', 'the "
        "second one', 'that') into their actual meaning from the history. If the "
        "follow-up is already standalone, return it completely unchanged. Respond "
        "with ONLY the rewritten question and nothing else — no preamble, no "
        "quotes, no explanation.\n\n"
        f"CONVERSATION HISTORY:\n{history_text}\n\n"
        f"FOLLOW-UP QUESTION: {question}\n\n"
        "STANDALONE QUESTION:"
    )
    try:
        standalone = call_claude_with_retry(client, model, prompt, max_tokens=150, retries=1, tracker=tracker)
        return standalone.strip().strip('"')
    except RuntimeError:
        return question  # condensation failed — fall back to the raw question rather than crash


def build_chat_prompt(
    original_question: str,
    retrieved_chunks: list[dict],
    history: list[tuple[str, str]],
) -> str:
    """
    Like query.py's build_prompt(), but conversation-aware: includes
    recent history so the model can refer back naturally ("as I
    mentioned above...") and correctly interpret a follow-up whose
    surface form still depends on context, even though retrieval
    already used the condensed standalone version.
    """
    if not retrieved_chunks:
        return (
            "You are a helpful assistant in an ongoing conversation. No relevant "
            "context was found in the user's notes for this question. Tell them "
            "plainly that you can't answer because nothing relevant was found.\n\n"
            f"Question: {original_question}"
        )

    context_blocks = "\n\n".join(
        f"[{i}] (source: {c['source_path']}, chunk #{c['chunk_index']})\n{c['text']}"
        for i, c in enumerate(retrieved_chunks, start=1)
    )
    history_section = ""
    if history:
        history_section = f"CONVERSATION SO FAR:\n{format_history(history)}\n\n"

    return (
        "You are a helpful assistant in an ongoing conversation, answering "
        "questions using ONLY the context passages below, drawn from the user's "
        "personal notes. If the context doesn't contain enough information, say "
        "so plainly instead of guessing from outside knowledge. Citations apply "
        "only to the CONTEXT PASSAGES below — never cite the conversation history "
        "itself.\n\n"
        f"{RESPONSE_RULES}\n\n"
        f"{history_section}"
        f"CONTEXT PASSAGES:\n{context_blocks}\n\n"
        f"CURRENT QUESTION: {original_question}\n\nANSWER:"
    )


def print_compact_legend(retrieved: list[dict], citation_check: dict) -> None:
    print()
    for i, c in enumerate(retrieved, start=1):
        marker = "cited" if i in citation_check["citations_used"] else "not cited"
        location = c["source_path"]
        if c.get("heading"):
            location += f" [{c['heading']}]"
        print(f"  [{i}] {location} — {marker}")
    if citation_check["out_of_range"]:
        print(f"  ⚠ cited passage(s) {citation_check['out_of_range']} that don't exist")


def print_detailed_sources(retrieved: list[dict]) -> None:
    print()
    for i, c in enumerate(retrieved, start=1):
        location = c["source_path"]
        if c.get("heading"):
            location += f"  [{c['heading']}]"
        score = f"rerank={c['rerank_score']:.4f}" if "rerank_score" in c else ""
        snippet = c["text"][:200]
        print(f"  [{i}] {score}  {location}  (chunk #{c['chunk_index']})")
        print(f"      \"{snippet}{'…' if len(c['text']) > 200 else ''}\"")


def print_all_candidates(scored: list[dict], threshold: float = RERANK_THRESHOLD, min_k: int = MIN_K, max_k: int = MAX_K) -> None:
    """Show EVERY candidate from the dense top-CANDIDATE_K pool, with its
    rerank_score and whether it cleared the query-dependent-k threshold —
    unlike print_detailed_sources(), which only shows what survived
    selection. This is the actual diagnostic tool: it answers "was the
    chunk I expected even in the candidate pool, and if so, why did it
    get filtered out."""
    print(f"\n  Threshold={threshold}, min_k={min_k}, max_k={max_k}")
    print(f"  {len(scored)} candidate(s) from dense retrieval, all scored by the cross-encoder:\n")
    for i, c in enumerate(scored, start=1):
        score = c.get("rerank_score")
        cleared = "KEPT   " if (score is not None and score >= threshold) else "dropped"
        location = c["source_path"]
        if c.get("heading"):
            location += f"  [{c['heading']}]"
        score_str = f"{score:+.4f}" if score is not None else "  n/a  "
        print(f"  [{cleared}] rerank={score_str}  {location}  (chunk #{c['chunk_index']})")
        print(f"           \"{c['text'][:150]}{'…' if len(c['text']) > 150 else ''}\"")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your notes.")
    parser.add_argument("--resume", action="store_true", help="Resume your most recent session.")
    parser.add_argument("--resume-id", default=None, help="Resume a specific session by ID (see the 'sessions' command).")
    args = parser.parse_args()

    if not os.path.isdir(CHROMA_PERSIST_DIR):
        print(f"Vector database not found at {CHROMA_PERSIST_DIR}. Run build_index.py first.")
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Set ANTHROPIC_API_KEY first: export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR, settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.get_collection(COLLECTION_NAME)
    anthropic_client = Anthropic(api_key=api_key)

    history: list[tuple[str, str]] = []
    session_id = new_session_id()
    tracker = UsageTracker()

    resume_id = args.resume_id or (most_recent_session_id() if args.resume else None)
    if resume_id:
        loaded = load_session(resume_id)
        if loaded:
            history = messages_to_history(loaded["messages"])
            session_id = resume_id
            saved_usage = loaded.get("usage_summary") or {}
            tracker.call_count = saved_usage.get("call_count", 0)
            tracker.input_tokens = saved_usage.get("input_tokens", 0)
            tracker.output_tokens = saved_usage.get("output_tokens", 0)
            print(f"Resumed session '{session_id}' — {len(history)} prior turn(s) loaded, "
                  f"{tracker.call_count} prior API call(s) counted toward usage.")
        else:
            print(f"Couldn't find session '{resume_id}' — starting a new session instead.")

    last_retrieved: list[dict] = []
    last_all_scored: list[dict] = []
    last_question: str | None = None
    last_answer: str | None = None

    print(f"\nChat with your notes. Session ID: {session_id}")
    print("Commands: 'exit' to quit, 'sources' for the last answer's kept sources, 'debug' for EVERY "
          "candidate and its score, 'verify' to fact-check the last answer's citations (one extra API "
          "call), 'usage' for cumulative token/cost totals, 'sessions' to list past conversations, "
          "'search <keyword>' to find a past conversation by content.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in EXIT_COMMANDS:
            print("Exiting.")
            break
        if question.lower() == "sources":
            if last_retrieved:
                print_detailed_sources(last_retrieved)
            else:
                print("No question asked yet this session.")
            continue
        if question.lower() == "debug":
            if last_all_scored:
                print_all_candidates(last_all_scored)
            else:
                print("No question asked yet this session.")
            continue
        if question.lower() == "usage":
            print(f"  {tracker.format_session_summary()}")
            continue
        if question.lower() == "sessions":
            past = list_sessions()
            if not past:
                print("No saved sessions yet.")
            else:
                for s in past[:15]:
                    marker = " (current)" if s["session_id"] == session_id else ""
                    print(f"  {s['session_id']}{marker}  —  {s['message_count']} message(s)  —  "
                          f"\"{s['first_question'][:60]}{'…' if len(s['first_question']) > 60 else ''}\"")
                print(f"\n  Resume any of these with: python chat.py --resume-id <session_id>")
            continue
        if question.lower().startswith("search "):
            keyword = question[len("search "):].strip()
            # Accept both `search Rational Agent` and `search "Rational Agent"` —
            # strip one layer of matching surrounding quotes if present, since
            # people naturally quote multi-word search terms out of habit.
            for quote_pair in ('""', "''", "“”"):
                if len(keyword) >= 2 and keyword[0] == quote_pair[0] and keyword[-1] == quote_pair[1]:
                    keyword = keyword[1:-1].strip()
                    break
            if not keyword:
                print("Usage: search <keyword>")
                continue
            results = search_sessions(keyword)
            if not results:
                print(f"  No past sessions mention '{keyword}'.")
            else:
                for r in results[:10]:
                    print(f"  {r['session_id']}  —  ...{r['matching_snippet']}...")
                print(f"\n  Resume any of these with: python chat.py --resume-id <session_id>")
            continue
        if question.lower() == "verify":
            if not last_answer:
                print("No question asked yet this session.")
                continue
            if not last_retrieved:
                print("The last answer had no retrieved sources to verify against.")
                continue
            print("  Checking each citation's claim against its actual passage...")
            try:
                issues = verify_answer(last_question, last_answer, last_retrieved, anthropic_client, GENERATION_MODEL, tracker=tracker)
            except Exception as exc:
                print(f"  Verification failed: {exc}")
                continue
            if not issues:
                print("  ✅ All cited claims are supported by their passages.")
            else:
                print(f"  ⚠ {len(issues)} claim(s) NOT well-supported by their citation:\n")
                for issue in issues:
                    print(f"  CLAIM: {issue['claim']}")
                    print(f"  CITED AS: {issue['cited_as']}")
                    print(f"  ISSUE: {issue['issue']}\n")
            continue

        standalone_question = condense_followup(question, history, anthropic_client, tracker=tracker)
        if standalone_question != question:
            print(f"  (interpreting as: \"{standalone_question}\")")

        candidates = retrieve(standalone_question, model, collection, top_k=CANDIDATE_K)
        scored = score_candidates(standalone_question, candidates)
        retrieved = select_by_threshold(scored, threshold=RERANK_THRESHOLD, min_k=MIN_K, max_k=MAX_K)
        last_all_scored = scored
        last_retrieved = retrieved

        if not retrieved:
            no_source_msg = "I couldn't find anything relevant to that in your notes."
            print(f"\nAssistant: {no_source_msg}\n")
            history.append((question, no_source_msg))
            last_question = question
            last_answer = no_source_msg
            save_session(session_id, history, tracker.session_summary())
            continue

        prompt = build_chat_prompt(question, retrieved, history)
        try:
            answer = call_claude_with_retry(anthropic_client, GENERATION_MODEL, prompt, tracker=tracker)
        except RuntimeError as exc:
            print(f"\nCouldn't get an answer after retrying ({exc}). Try asking again.\n")
            continue

        print(f"\nAssistant: {answer.strip()}")

        citation_check = validate_citations(answer, num_passages=len(retrieved))
        print_compact_legend(retrieved, citation_check)
        print(f"\n  ({tracker.format_session_summary()})")
        print()

        history.append((question, answer.strip()))
        last_question = question
        last_answer = answer.strip()
        save_session(session_id, history, tracker.session_summary())


if __name__ == "__main__":
    main()
