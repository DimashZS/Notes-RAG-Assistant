"""
Web UI for the notes RAG assistant, built on Streamlit.

Same pipeline as chat.py (dense retrieval -> rerank -> query condensation
for follow-ups -> grounded generation with citations) — this file adds
no new retrieval/generation logic of its own, it just wraps the already-
tested functions from query.py and chat.py in a browser interface
instead of a terminal REPL.

    streamlit run app.py

Streamlit re-runs this entire script top-to-bottom on every interaction,
so expensive objects (the embedding model, the Chroma collection, the
Anthropic client) are wrapped in @st.cache_resource — loaded once per
session, not once per click.

VISUAL DESIGN — "Blueprint": grounded in the fact that Computer
Architecture is one of the actual subjects in the notes this was built
against, and that citations ARE schematic callouts — a number in the
text pointing to its exact legend entry. Cool paper background (not
the common cream/terracotta AI-design default), IBM Plex Mono for
labels/citations (technical register, ties to the CS subject) paired
with IBM Plex Serif for body text (reading comfort) — same type
superfamily, different roles, so they read as coordinated rather than
arbitrary. See .streamlit/config.toml for the base theme.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime

import streamlit as st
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
    EMBEDDING_MODEL_NAME,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    CORPUS_PATH,
    CANDIDATE_K,
    DEFAULT_TOP_K,
    GENERATION_MODEL,
)
from chat import condense_followup, build_chat_prompt
from usage import UsageTracker
from feedback import log_feedback, feedback_summary
from notes_editor import save_note, save_uploaded_file, SUPPORTED_UPLOAD_EXTENSIONS
from ingest import NOTES_DIR, load_file_texts
from flashcards import (
    generate_flashcards,
    initial_review_state,
    reveal_answer,
    record_answer,
    continue_after_flash,
    go_to_card,
)
from quiz import (
    generate_quiz,
    initial_quiz_state,
    select_answer as quiz_select_answer,
    next_question as quiz_next_question,
)

st.set_page_config(page_title="Notes Assistant", page_icon="📐", layout="wide")

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Serif:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Serif', Georgia, serif;
}

[data-testid="stCaption"], [data-testid="stMetric"] label,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'IBM Plex Mono', monospace !important;
}

[data-testid="stSidebar"] h2 {
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: #5B6672;
}

.callout-tag {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    color: #1D4E89;
    border: 1px solid #C7D3DD;
    border-radius: 3px;
    padding: 0 5px;
    margin-right: 4px;
    text-decoration: none;
    background: #FFFFFF;
}
a.callout-tag:hover {
    background: #1D4E89;
    color: #FFFFFF;
}

[data-testid="stExpander"] {
    border: 1px solid #C7D3DD !important;
    border-radius: 4px !important;
}

.source-card {
    border-left: 2px solid #C7D3DD;
    padding-left: 10px;
    margin-bottom: 10px;
}
.source-card.cited {
    border-left: 2px solid #2A7F62;
}

.flashcard {
    background: #FFFFFF;
    border: 1px solid #C7D3DD;
    border-radius: 12px;
    padding: 40px 28px;
    min-height: 200px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    font-size: 1.3rem;
    font-weight: 500;
    margin-bottom: 10px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
}
.flashcard.flash-wrong {
    background: #FBE9E7;
    color: #B3261E;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.15rem;
}
.flashcard.flash-right {
    background: #E6F4EF;
    color: #2A7F62;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.15rem;
}

.quiz-option {
    border: 1px solid #C7D3DD;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
}
.quiz-option.correct {
    border: 2px solid #2A7F62;
    background: #E6F4EF;
}
.quiz-option.wrong {
    border: 2px solid #B3261E;
    background: #FBE9E7;
}
.quiz-marker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 4px;
}
.quiz-option.correct .quiz-marker { color: #2A7F62; }
.quiz-option.wrong .quiz-marker { color: #B3261E; }
.quiz-explanation {
    font-size: 0.85rem;
    color: #5B6672;
    margin-top: 4px;
}

/* Fixed-corner stat widgets. NOTE: Streamlit's own chat_input floats
   near the bottom of the chat column too — these sit at the true
   left/right edges of the viewport specifically to avoid that, but
   this genuinely needs a visual check in a real browser, not just
   "does it render without crashing." */
.corner-widget {
    position: fixed;
    bottom: 12px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #5B6672;
    background: rgba(255, 255, 255, 0.92);
    padding: 3px 9px;
    border-radius: 6px;
    border: 1px solid #C7D3DD;
    z-index: 999;
}
.corner-widget.corner-left { left: 12px; }
.corner-widget.corner-right { right: 12px; }
</style>
"""


def inject_theme_css() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource(show_spinner=False)
def load_collection():
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR, settings=ChromaSettings(anonymized_telemetry=False))
    return client.get_collection(COLLECTION_NAME)


@st.cache_resource(show_spinner=False)
def load_anthropic_client(api_key: str):
    return Anthropic(api_key=api_key)


def history_pairs() -> list[tuple[str, str]]:
    """Extract completed (question, answer) pairs from session state for
    condensation/prompt context — excludes the in-progress current turn."""
    pairs = []
    messages = st.session_state.get("messages", [])
    for i in range(0, len(messages) - 1, 2):
        if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant":
            pairs.append((messages[i]["content"], messages[i + 1]["content"]))
    return pairs


def linkify_citations(answer: str, message_idx: int) -> str:
    """
    Replace [n] citation markers with in-page anchor links styled as
    callout tags, jumping to the matching source card below.
    message_idx scopes anchor IDs so multiple messages don't collide.
    """
    def repl(match: re.Match) -> str:
        n = match.group(1)
        return f'<a href="#source-{message_idx}-{n}" class="callout-tag">{n}</a>'
    return re.sub(r"\[(\d+)\]", repl, answer)


def render_sources(retrieved: list[dict], citation_check: dict, message_idx: int) -> None:
    with st.expander(f"Sources ({len(retrieved)} retrieved)"):
        if citation_check["out_of_range"]:
            st.warning(f"Model cited passage number(s) {citation_check['out_of_range']} "
                       f"that don't exist in what was retrieved.")
        for i, c in enumerate(retrieved, start=1):
            is_cited = i in citation_check["citations_used"]
            location = c["source_path"]
            if c.get("heading"):
                location += f"  \u203a  {c['heading']}"
            st.markdown(f'<div id="source-{message_idx}-{i}"></div>', unsafe_allow_html=True)
            card_class = "source-card cited" if is_cited else "source-card"
            marker = "✅ cited" if is_cited else "— not cited"
            st.markdown(
                f'<div class="{card_class}"><span class="callout-tag">{i}</span> '
                f'<strong>{location}</strong> ({marker})</div>',
                unsafe_allow_html=True,
            )
            st.caption(c["text"][:300] + ("…" if len(c["text"]) > 300 else ""))


def render_latency(latency: dict) -> None:
    st.caption(
        f"⏱ condense: {latency['condense']:.2f}s · retrieve: {latency['retrieve']:.2f}s · "
        f"rerank: {latency['rerank']:.2f}s · generate: {latency['generate']:.2f}s · "
        f"total: {latency['total']:.2f}s"
    )


def render_feedback(message_idx: int, question: str, answer: str, retrieved_sources: list[str]) -> None:
    """Thumbs up/down widget. Logs on first interaction only — Streamlit
    reruns the whole script on every click, so without tracking whether
    this message already got feedback, a rerun would silently
    re-log the same vote."""
    logged_key = f"feedback_logged_{message_idx}"
    if st.session_state.get(logged_key):
        st.caption("Thanks for the feedback.")
        return

    rating = st.feedback("thumbs", key=f"feedback_widget_{message_idx}")
    if rating is not None:
        log_feedback(question, answer, retrieved_sources, "up" if rating == 1 else "down")
        st.session_state[logged_key] = True
        st.rerun()


@st.cache_data(show_spinner=False)
def get_indexed_files_summary(_collection, cache_key: int) -> list[dict]:
    """
    Returns [{source_path, chunk_count}] sorted by source_path. cache_key
    (the collection's chunk count) busts the cache after a reindex —
    _collection itself is unhashable so it's excluded from Streamlit's
    cache key via the leading underscore convention.
    """
    all_meta = _collection.get(include=["metadatas"])["metadatas"]
    counts: dict[str, int] = {}
    for meta in all_meta:
        path = meta.get("source_path", "unknown")
        counts[path] = counts.get(path, 0) + 1
    return [{"source_path": p, "chunk_count": c} for p, c in sorted(counts.items())]


def _file_icon(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return {".pdf": "📕", ".rtf": "📝", ".md": "📄", ".txt": "📄"}.get(ext, "📄")


def render_sources_list(collection) -> None:
    """Always-visible list of indexed files — not tucked in a collapsed
    expander, so it reads the way a real 'sources' panel should."""
    st.markdown("### Sources")
    files = get_indexed_files_summary(collection, collection.count())
    if not files:
        st.caption("No sources indexed yet — add one below.")
        return
    for f in files:
        icon = _file_icon(f["source_path"])
        st.markdown(f"{icon} {f['source_path']}  `{f['chunk_count']}`")


def render_add_source() -> None:
    """
    Add a source two ways: upload a real file directly (no external
    tool needed), or write/paste a note as text. Both end up as a real
    file in notes/ going through the exact same ingest/chunk/embed
    pipeline as anything imported from Notion.
    """
    # Streamlit forbids setting session_state for a widget key AFTER
    # that widget has already rendered in the same script run — so
    # "clearing the form" after a successful save can't just reset the
    # input directly. Instead, the widget keys include a version
    # counter; bumping it on save gives the next rerun BRAND NEW keys
    # with no prior session_state entry, which render empty — same
    # visual effect, without hitting that restriction. Shared across
    # both the uploader and the text inputs below so one save clears both.
    version = st.session_state.get("note_editor_version", 0)

    with st.expander("➕ Add source"):
        st.caption(f"Upload a file ({', '.join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))}) "
                   f"or write directly below.")

        uploaded = st.file_uploader(
            "Upload a file",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_UPLOAD_EXTENSIONS)],
            key=f"file_uploader_{version}",
        )
        if uploaded is not None and st.button("Add this file", key="confirm_upload"):
            try:
                filename = save_uploaded_file(uploaded.name, uploaded.getvalue(), NOTES_DIR)
                with st.spinner("Indexing your new source..."):
                    import build_index as build_index_module
                    build_index_module.build_index()
                    load_collection.clear()
                    get_indexed_files_summary.clear()
                st.success(f"Added \u201c{filename}\u201d and indexed — ask about it right away.")
                st.session_state["note_editor_version"] = version + 1
                st.rerun()
            except Exception as exc:
                st.error(f"Couldn't add file: {exc}")

        st.divider()
        st.caption("Or write a note directly:")
        title = st.text_input("Title", key=f"note_title_input_{version}")
        content = st.text_area("Content", height=150, key=f"note_content_input_{version}")
        if st.button("Save note", key="save_note_btn"):
            if not content.strip():
                st.warning("Write something first — nothing to save yet.")
            else:
                try:
                    filename = save_note(title or "Untitled Note", content, NOTES_DIR)
                    with st.spinner("Indexing your new note..."):
                        import build_index as build_index_module
                        build_index_module.build_index()
                        load_collection.clear()
                        get_indexed_files_summary.clear()
                    st.success(f"Saved as \u201c{filename}\u201d and indexed — ask about it right away.")
                    st.session_state["note_editor_version"] = version + 1
                    st.rerun()
                except Exception as exc:
                    st.error(f"Couldn't save: {exc}")


def render_example_questions(collection) -> str | None:
    """Content-grounded example prompts on the empty chat state — built
    from the actual indexed file names rather than generic filler text."""
    files = get_indexed_files_summary(collection, collection.count())
    if not files:
        return None
    sample = [f["source_path"] for f in files[:3]]

    st.markdown("**Try asking:**")
    clicked = None
    cols = st.columns(len(sample))
    for col, path in zip(cols, sample):
        label = os.path.splitext(os.path.basename(path))[0]
        with col:
            if st.button(f"What does \u201c{label}\u201d cover?", key=f"example_{path}", use_container_width=True):
                clicked = f"What does {label} cover?"
    return clicked


def export_conversation_markdown() -> str:
    lines = [f"# Notes Assistant conversation", f"Exported {datetime.now().isoformat()}", ""]
    for msg in st.session_state.get("messages", []):
        if msg["role"] == "user":
            lines.append(f"## Q: {msg['content']}\n")
        else:
            lines.append(msg["content"])
            if "retrieved" in msg:
                sources = ", ".join(c["source_path"] for c in msg["retrieved"])
                lines.append(f"\n*Sources: {sources}*\n")
    return "\n".join(lines)


def render_studio_panel(collection, anthropic_client, tracker) -> None:
    """
    Icon-launched tool panel. Only Flashcards and Test are real — no
    placeholder icons for audio/video/mindmap/etc, since a button that
    does nothing when clicked is worse UX than not having the button
    at all. Built so more real tools can be added the same way later
    (toggle button -> session_state flag -> conditional render).
    """
    st.markdown("### Studio")
    icon_cols = st.columns(2)
    with icon_cols[0]:
        if st.button("🗂️  Flashcards", key="studio_flashcards_toggle", use_container_width=True):
            current = st.session_state.get("studio_open_tool")
            st.session_state["studio_open_tool"] = None if current == "flashcards" else "flashcards"
            st.rerun()
    with icon_cols[1]:
        if st.button("🧪  Test", key="studio_quiz_toggle", use_container_width=True):
            current = st.session_state.get("studio_open_tool")
            st.session_state["studio_open_tool"] = None if current == "quiz" else "quiz"
            st.rerun()

    open_tool = st.session_state.get("studio_open_tool")
    if open_tool == "flashcards":
        render_flashcard_tool(collection, anthropic_client, tracker)
    elif open_tool == "quiz":
        render_quiz_tool(collection, anthropic_client, tracker)


def render_flashcard_tool(collection, anthropic_client, tracker) -> None:
    """Generate a flashcard deck from any indexed note and review it —
    the generation itself calls the API once per deck; review afterward
    is entirely local (no further API calls)."""
    files = get_indexed_files_summary(collection, collection.count())
    if not files:
        st.caption("Index some notes first.")
        return

    file_options = [f["source_path"] for f in files]
    selected_file = st.selectbox("Generate from", file_options, key="flashcard_source_select")
    count = st.slider("Number of cards", 5, 30, 10, key="flashcard_count_select")

    if st.button("Generate flashcards", key="flashcard_generate_btn"):
        with st.spinner("Generating flashcards..."):
            texts = load_file_texts(NOTES_DIR)
            content = texts.get(selected_file, "")
            if not content:
                st.error("Couldn't read that file's content.")
            else:
                cards = generate_flashcards(
                    selected_file, content, anthropic_client, GENERATION_MODEL,
                    count=count, tracker=tracker,
                )
                if not cards:
                    st.error("Couldn't generate flashcards from that content — try again, "
                              "or pick a different file.")
                else:
                    st.session_state["flashcard_deck"] = cards
                    st.session_state["flashcard_deck_source"] = selected_file
                    st.session_state["flashcard_review"] = initial_review_state(len(cards))
                    st.rerun()

    deck = st.session_state.get("flashcard_deck")
    review = st.session_state.get("flashcard_review")
    if deck and review:
        st.caption(f"From: {st.session_state.get('flashcard_deck_source', '')}")
        render_flashcard_review(deck, review)


def render_flashcard_review(deck: list[dict], review: dict) -> None:
    idx = review["index"]
    card = deck[idx]
    st.caption(f"{idx + 1} of {review['deck_size']}")

    if review["stage"] == "flash":
        wrong = review["last_result"] == "wrong"
        message = "You'll get it next time!" if wrong else "Nice!"
        css_class = "flashcard flash-wrong" if wrong else "flashcard flash-right"
        st.markdown(f'<div class="{css_class}">{message}</div>', unsafe_allow_html=True)
    elif review["stage"] == "back":
        st.markdown(f'<div class="flashcard">{card["back"]}</div>', unsafe_allow_html=True)
    else:  # "front"
        st.markdown(f'<div class="flashcard">{card["front"]}</div>', unsafe_allow_html=True)

    if review["stage"] == "front":
        if st.button("Show answer", key="fc_show_answer", use_container_width=True):
            st.session_state["flashcard_review"] = reveal_answer(review)
            st.rerun()
    elif review["stage"] == "flash":
        if st.button("Continue", key="fc_continue", use_container_width=True):
            st.session_state["flashcard_review"] = continue_after_flash(review)
            st.rerun()

    # Bottom row matches the reference layout: prev arrow, a wrong-count
    # badge, a right-count badge, next arrow. The count buttons double
    # as the grading action — disabled until the answer's been revealed,
    # so a card can't get graded before it's actually been seen.
    nav_prev, wrong_col, right_col, nav_next = st.columns(4)
    with nav_prev:
        if st.button("⬅", key="fc_nav_prev", disabled=(idx == 0), use_container_width=True):
            st.session_state["flashcard_review"] = go_to_card(review, idx - 1)
            st.rerun()
    with wrong_col:
        if st.button(f"✗ {review['incorrect']}", key="fc_wrong",
                      disabled=(review["stage"] != "back"), use_container_width=True):
            st.session_state["flashcard_review"] = record_answer(review, correct=False)
            st.rerun()
    with right_col:
        if st.button(f"✓ {review['correct']}", key="fc_right",
                      disabled=(review["stage"] != "back"), use_container_width=True):
            st.session_state["flashcard_review"] = record_answer(review, correct=True)
            st.rerun()
    with nav_next:
        if st.button("➡", key="fc_nav_next", disabled=(idx == review["deck_size"] - 1), use_container_width=True):
            st.session_state["flashcard_review"] = go_to_card(review, idx + 1)
            st.rerun()


def render_quiz_tool(collection, anthropic_client, tracker) -> None:
    """Generate a multiple-choice quiz from any indexed note. Same
    pattern as flashcards: one API call to generate the deck, then
    the whole quiz is taken locally with no further API calls."""
    files = get_indexed_files_summary(collection, collection.count())
    if not files:
        st.caption("Index some notes first.")
        return

    file_options = [f["source_path"] for f in files]
    selected_file = st.selectbox("Generate from", file_options, key="quiz_source_select")
    count = st.slider("Number of questions", 5, 20, 10, key="quiz_count_select")

    if st.button("Generate quiz", key="quiz_generate_btn"):
        with st.spinner("Generating quiz..."):
            texts = load_file_texts(NOTES_DIR)
            content = texts.get(selected_file, "")
            if not content:
                st.error("Couldn't read that file's content.")
            else:
                questions = generate_quiz(
                    selected_file, content, anthropic_client, GENERATION_MODEL,
                    count=count, tracker=tracker,
                )
                if not questions:
                    st.error("Couldn't generate a quiz from that content — try again, "
                              "or pick a different file.")
                else:
                    st.session_state["quiz_questions"] = questions
                    st.session_state["quiz_source"] = selected_file
                    st.session_state["quiz_state"] = initial_quiz_state(len(questions))
                    st.rerun()

    questions = st.session_state.get("quiz_questions")
    state = st.session_state.get("quiz_state")
    if questions and state:
        st.caption(f"From: {st.session_state.get('quiz_source', '')}")
        render_quiz_review(questions, state)


def render_quiz_review(questions: list[dict], state: dict) -> None:
    idx = state["index"]
    q = questions[idx]
    st.caption(f"{idx + 1} of {state['deck_size']}  ·  "
               f"{state['correct_count']} correct of {state['answered_count']} answered")
    st.markdown(f"**{q['question']}**")

    if state["stage"] == "question":
        for opt in q["options"]:
            if st.button(f"{opt['letter']}. {opt['text']}", key=f"quiz_opt_{idx}_{opt['letter']}",
                          use_container_width=True):
                correct_letter = next(o["letter"] for o in q["options"] if o["correct"])
                st.session_state["quiz_state"] = quiz_select_answer(state, opt["letter"], correct_letter)
                st.rerun()
        if q.get("hint"):
            with st.expander("💡 Hint"):
                st.caption(q["hint"])
    else:  # "answered"
        selected = state["selected_letter"]
        for opt in q["options"]:
            if opt["correct"]:
                css_class, marker = "quiz-option correct", "✓ Correct answer"
            elif opt["letter"] == selected:
                css_class, marker = "quiz-option wrong", "✗ Not quite"
            else:
                css_class, marker = "quiz-option", ""
            marker_html = f'<div class="quiz-marker">{marker}</div>' if marker else ""
            st.markdown(
                f'<div class="{css_class}"><strong>{opt["letter"]}. {opt["text"]}</strong>'
                f'{marker_html}<div class="quiz-explanation">{opt["explanation"]}</div></div>',
                unsafe_allow_html=True,
            )
        if st.button("Next", key="quiz_next", use_container_width=True):
            st.session_state["quiz_state"] = quiz_next_question(state)
            st.rerun()


def main() -> None:
    inject_theme_css()
    st.title("📐 Notes Assistant")
    st.caption("Retrieval-augmented Q&A over your personal notes — dense retrieval, cross-encoder re-ranking, cited answers.")

    if not os.path.isdir(CHROMA_PERSIST_DIR):
        st.error(f"No index found at `{CHROMA_PERSIST_DIR}`. Run `python build_index.py` in this folder first, "
                 f"then reload this page.")
        st.stop()

    api_key = os.environ.get("ANTHROPIC_API_KEY") or st.session_state.get("api_key")
    with st.sidebar:
        st.header("Setup")
        if not api_key:
            api_key_input = st.text_input("Anthropic API key", type="password",
                                           help="Not saved anywhere — only kept for this browser session.")
            if api_key_input:
                st.session_state["api_key"] = api_key_input
                api_key = api_key_input
        else:
            st.success("API key loaded.")

        st.divider()
        st.header("Materials")
        try:
            collection = load_collection()
            st.markdown(
                f'<div class="corner-widget corner-left">chunks indexed: {collection.count()}</div>',
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"Couldn't read the index: {exc}")
            st.stop()
        if os.path.isfile(CORPUS_PATH):
            st.caption("Hybrid/BM25 corpus available (used for eval comparisons, not the live query path).")
        render_sources_list(collection)
        render_add_source()

        st.divider()
        st.header("Maintenance")
        if st.button("🔄 Rebuild index", help="Incremental — only re-embeds files that changed since the last build."):
            with st.spinner("Rebuilding index (this can take a while on first run or after big changes)..."):
                try:
                    import build_index as build_index_module
                    build_index_module.build_index()
                    load_collection.clear()
                    get_indexed_files_summary.clear()
                    st.success("Index rebuilt.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Rebuild failed: {exc}")

        if os.environ.get("NOTION_API_KEY"):
            if st.button("📥 Sync from Notion + rebuild"):
                with st.spinner("Syncing from Notion..."):
                    try:
                        from notion_client import Client as NotionClient
                        import notion_sync as notion_sync_module
                        import build_index as build_index_module

                        notion_client = NotionClient(auth=os.environ["NOTION_API_KEY"])
                        sync_summary = notion_sync_module.sync(notion_client)
                        st.info(f"Notion sync: {sync_summary}")
                        build_index_module.build_index()
                        load_collection.clear()
                        get_indexed_files_summary.clear()
                        st.success("Synced and rebuilt.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Sync failed: {exc}")

    if not api_key:
        st.info("Enter your Anthropic API key in the sidebar to start chatting.")
        st.stop()

    if "usage_tracker" not in st.session_state:
        st.session_state["usage_tracker"] = UsageTracker()
    tracker = st.session_state["usage_tracker"]

    model = load_embedding_model()
    collection = load_collection()
    anthropic_client = load_anthropic_client(api_key)

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # --- Three-panel layout: sidebar (materials, above) | chat (center) | tools (right) ---
    chat_col, tools_col = st.columns([2, 1], gap="large")

    with tools_col:
        summary = tracker.session_summary()
        st.markdown(
            f'<div class="corner-widget corner-right">'
            f'{summary["call_count"]} calls · ${summary["total_cost_usd"]:.4f} · '
            f'{summary["input_tokens"]:,} in / {summary["output_tokens"]:,} out'
            f'</div>',
            unsafe_allow_html=True,
        )

        fb_summary = feedback_summary()
        if fb_summary["total"] > 0:
            st.caption(f"👍 {fb_summary['up']}  ·  👎 {fb_summary['down']}  ·  {fb_summary['total']} votes logged")
        else:
            st.caption("No feedback logged yet — rate answers to start building a real eval set from usage.")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Clear chat", use_container_width=True):
                st.session_state["messages"] = []
                st.rerun()
        with col_b:
            if st.session_state.get("messages"):
                st.download_button(
                    "Export",
                    data=export_conversation_markdown(),
                    file_name=f"conversation_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

        st.divider()
        render_studio_panel(collection, anthropic_client, tracker)

    with chat_col:
        for i, msg in enumerate(st.session_state["messages"]):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and "retrieved" in msg:
                    st.markdown(linkify_citations(msg["content"], i), unsafe_allow_html=True)
                    render_sources(msg["retrieved"], msg["citation_check"], i)
                    if "latency" in msg:
                        render_latency(msg["latency"])
                    render_feedback(i, msg.get("question", ""), msg["content"],
                                     [c["source_path"] for c in msg["retrieved"]])
                else:
                    st.markdown(msg["content"])

        example_clicked = None
        if not st.session_state["messages"]:
            example_clicked = render_example_questions(collection)

        question = st.session_state.pop("pending_question", None) or example_clicked or st.chat_input("Ask something about your notes...")
        if not question:
            return

        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        history = history_pairs()
        t_start = time.perf_counter()

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                standalone_question = condense_followup(question, history, anthropic_client, tracker=tracker)
                t_condense = time.perf_counter()
                if standalone_question != question:
                    st.caption(f"Interpreting as: \u201c{standalone_question}\u201d")

                candidates = retrieve(standalone_question, model, collection, top_k=CANDIDATE_K)
                t_retrieve = time.perf_counter()
                retrieved = rerank_adaptive(standalone_question, candidates)
                t_rerank = time.perf_counter()

                if not retrieved:
                    answer = "I couldn't find anything relevant to that in your notes."
                    st.markdown(answer)
                    st.session_state["messages"].append({"role": "assistant", "content": answer})
                    return

                prompt = build_chat_prompt(question, retrieved, history)
                try:
                    answer = call_claude_with_retry(anthropic_client, GENERATION_MODEL, prompt, tracker=tracker)
                except RuntimeError as exc:
                    st.error(f"Couldn't get an answer after retrying: {exc}")
                    return
                t_generate = time.perf_counter()

            message_idx = len(st.session_state["messages"])
            st.markdown(linkify_citations(answer, message_idx), unsafe_allow_html=True)
            citation_check = validate_citations(answer, num_passages=len(retrieved))
            render_sources(retrieved, citation_check, message_idx)

            latency = {
                "condense": t_condense - t_start,
                "retrieve": t_retrieve - t_condense,
                "rerank": t_rerank - t_retrieve,
                "generate": t_generate - t_rerank,
                "total": t_generate - t_start,
            }
            render_latency(latency)
            render_feedback(message_idx, question, answer, [c["source_path"] for c in retrieved])

        st.session_state["messages"].append({
            "role": "assistant",
            "content": answer,
            "question": question,
            "retrieved": retrieved,
            "citation_check": citation_check,
            "latency": latency,
        })


if __name__ == "__main__":
    main()
