"""
CLI entry point: retrieve relevant chunks (dense embeddings), re-rank
with a cross-encoder for precision, build a grounded prompt, call the
Anthropic API, print answer + sources.

    export ANTHROPIC_API_KEY=sk-ant-...
    python query.py "What did I write about backpropagation?"

Why dense + rerank, not hybrid: an eval harness comparison (see
evaluate.py) across 34 questions on a 30-note, topically-overlapping
corpus showed BM25/hybrid search consistently *reduced* recall@1
compared to dense embeddings alone — BM25 rewards exact keyword
overlap regardless of whether that document is actually the best
answer, and that noise sometimes survived even after re-ranking. A
direct dense_rerank comparison (dense candidates -> cross-encoder,
skipping BM25 entirely) matched hybrid+rerank's results exactly,
confirming hybrid wasn't contributing anything measurable at this
corpus size. So the default path here is dense retrieval -> cross-
encoder re-rank. hybrid_retrieve(), retrieve_bm25(), and
reciprocal_rank_fusion() are kept in this module — hybrid search may
still earn its keep on a much larger or more keyword-sensitive corpus,
and evaluate.py can still measure that if/when it's worth revisiting.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from anthropic import Anthropic

from bm25_store import CORPUS_FILENAME, CorpusEntry, build_bm25, load_corpus, tokenize
from rerank import rerank, rerank_adaptive
from verify import verify_answer
from config import CONFIG
from usage import UsageTracker

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = CONFIG["embedding"]["model_name"]
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
CORPUS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), CORPUS_FILENAME)
COLLECTION_NAME = CONFIG["index"]["collection_name"]
DEFAULT_TOP_K = CONFIG["retrieval"]["default_top_k"]
CANDIDATE_K = CONFIG["retrieval"]["candidate_k"]  # how many candidates each retriever contributes before fusion
RRF_K = 60  # standard Reciprocal Rank Fusion damping constant
# Verify this against docs.claude.com/en/docs/about-claude/models before
# relying on it — model identifiers change and this one may be stale.
GENERATION_MODEL = CONFIG["generation"]["model_name"]


def retrieve(question: str, model: SentenceTransformer, collection, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Dense-only retrieval: embed the question, return top_k most similar chunks."""
    query_embedding = model.encode([question], convert_to_numpy=True, show_progress_bar=False)
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    retrieved = []
    for doc, meta, dist in zip(
        results.get("documents", [[]])[0],
        results.get("metadatas", [[]])[0],
        results.get("distances", [[]])[0],
    ):
        retrieved.append({
            "id": f"{meta.get('source_path', 'unknown')}::{meta.get('chunk_index', -1)}",
            "text": doc,
            "source_path": meta.get("source_path", "unknown"),
            "chunk_index": meta.get("chunk_index", -1),
            "heading": meta.get("heading") or None,
            "distance": round(dist, 4),
        })
    return retrieved


def retrieve_bm25(question: str, bm25, corpus: list[CorpusEntry], top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Keyword-only retrieval: BM25 score over the persisted chunk corpus."""
    scores = bm25.get_scores(tokenize(question))
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    retrieved = []
    for i in ranked_indices:
        entry = corpus[i]
        retrieved.append({
            "id": entry.id,
            "text": entry.text,
            "source_path": entry.source_path,
            "chunk_index": entry.chunk_index,
            "heading": entry.heading,
            "bm25_score": round(float(scores[i]), 4),
        })
    return retrieved


def reciprocal_rank_fusion(
    dense_results: list[dict],
    bm25_results: list[dict],
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = RRF_K,
) -> list[dict]:
    """
    Merge two ranked lists by rank, not raw score — cosine distance and
    BM25 score aren't on comparable scales, so combining them directly
    would let whichever metric has bigger numbers dominate. RRF sidesteps
    this: each item's contribution is 1/(rrf_k + its rank in that list),
    summed across both lists. A chunk ranked highly by BOTH retrievers
    rises to the top; a chunk only one retriever liked still gets a
    chance, just a smaller one.
    """
    fused: dict[str, dict] = {}

    for rank, item in enumerate(dense_results, start=1):
        entry = fused.setdefault(item["id"], {**item, "rrf_score": 0.0, "found_by": set()})
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        entry["found_by"].add("dense")

    for rank, item in enumerate(bm25_results, start=1):
        entry = fused.setdefault(item["id"], {**item, "rrf_score": 0.0, "found_by": set()})
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        entry["found_by"].add("bm25")

    merged = sorted(fused.values(), key=lambda e: e["rrf_score"], reverse=True)[:top_k]
    for e in merged:
        e["found_by"] = sorted(e["found_by"])
    return merged


def hybrid_retrieve(
    question: str,
    model: SentenceTransformer,
    collection,
    bm25,
    corpus: list[CorpusEntry],
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = CANDIDATE_K,
) -> list[dict]:
    """Run dense + BM25 retrieval independently, then fuse via RRF."""
    dense_results = retrieve(question, model, collection, top_k=candidate_k)
    bm25_results = retrieve_bm25(question, bm25, corpus, top_k=candidate_k)
    return reciprocal_rank_fusion(dense_results, bm25_results, top_k=top_k)


# Shared between single-shot (build_prompt) and multi-turn (chat.py's
# build_chat_prompt) — keeping this in one place means the two modes
# never silently drift apart in citation/synthesis/structure behavior.
RESPONSE_RULES = (
    "CITATION RULES:\n"
    "- After every sentence that states a fact from the passages, add the "
    "passage number(s) it came from in square brackets, e.g. 'Synthesized "
    "attributes flow upward from children [2].' or 'This is discussed in "
    "both places [1][3].'\n"
    "- Only cite passage numbers that actually appear below — never invent "
    "a number outside that range.\n"
    "- General framing sentences that don't state a specific fact (e.g. "
    "'Here's what your notes say:') don't need a citation.\n\n"
    "SYNTHESIS RULE:\n"
    "- If two or more passages state the same or overlapping fact, merge "
    "them into ONE sentence with a combined citation like [1][2], rather "
    "than restating the same fact once per source. Redundant restatement "
    "wastes the person's time even when each restatement is individually "
    "accurate.\n\n"
    "STRUCTURE RULE:\n"
    "- If the question has multiple distinct parts, or asks about topics "
    "that aren't closely related to each other, answer each part in its "
    "own short paragraph (or bullet point) with its own citations, rather "
    "than blending unrelated facts into one continuous narrative. Use a "
    "brief label for each part if that makes the separation clearer (e.g. "
    "'On the racket:' / 'On swimming:').\n"
    "- If the question is really just one focused topic, a single "
    "well-organized answer is better than artificial subdivision — only "
    "split when the parts are genuinely separate."
)


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    """Build a strict grounded-generation prompt from retrieved context only.

    Instructs the model to cite the numbered passage(s) behind every
    factual claim (e.g. "...flows upward toward the root [1]."), using
    the same [n] numbering as the context blocks below. This is what
    makes citations PRECISE rather than just "here are 5 sources that
    were retrieved" — you can trace any specific sentence in the answer
    back to the exact passage that supports it, not just the general
    pool of context the model saw.
    """
    if not retrieved_chunks:
        return (
            "You are a helpful assistant. No relevant context was found in the "
            "user's notes for this question. Tell the user plainly that you "
            "cannot answer because nothing relevant was found.\n\n"
            f"Question: {question}"
        )

    context_blocks = "\n\n".join(
        f"[{i}] (source: {c['source_path']}, chunk #{c['chunk_index']})\n{c['text']}"
        for i, c in enumerate(retrieved_chunks, start=1)
    )
    return (
        "You are a helpful assistant that answers questions using ONLY the "
        "context passages below, drawn from the user's personal notes. If the "
        "context doesn't contain enough information, say so plainly instead of "
        "guessing from outside knowledge.\n\n"
        f"{RESPONSE_RULES}\n\n"
        f"CONTEXT PASSAGES:\n{context_blocks}\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )


def extract_citation_numbers(answer: str) -> list[int]:
    """Parse bracket citations like [1] or [2][3] out of the answer text."""
    return [int(n) for n in re.findall(r"\[(\d+)\]", answer)]


def validate_citations(answer: str, num_passages: int) -> dict:
    """
    Check that every citation number the model used actually corresponds
    to a real retrieved passage. Catches the failure mode where a model
    cites a plausible-looking but nonexistent source (e.g. [7] when only
    5 passages were provided) — a subtle form of hallucination that's
    easy to miss just reading the answer, since the bracket LOOKS like
    a real citation either way.
    """
    cited = extract_citation_numbers(answer)
    valid_range = set(range(1, num_passages + 1))
    used = sorted(set(cited))
    out_of_range = sorted(n for n in used if n not in valid_range)
    uncited_passages = sorted(valid_range - set(cited))
    return {
        "citations_used": used,
        "out_of_range": out_of_range,  # non-empty = the model hallucinated a citation number
        "uncited_passages": uncited_passages,  # retrieved but never actually cited
        "has_any_citation": len(cited) > 0,
    }


def _extract_text(response) -> str | None:
    """
    Find the answer text in a response's content blocks.

    Bug this fixes: response.content[0] is NOT always the text block.
    When extended thinking is active, Claude returns a 'thinking' block
    BEFORE the 'text' block — content[0] is the reasoning, content[1]
    is the actual answer. Blindly reading content[0].text silently
    returns None/empty on exactly those responses (harder questions
    that trigger visible thinking), which looked like "the API
    randomly returns nothing" but was actually "we read the wrong
    block every time thinking was present." This walks ALL blocks and
    returns the first one that's actually type 'text'.
    """
    if not response.content:
        return None
    for block in response.content:
        if getattr(block, "type", None) == "text" and getattr(block, "text", None):
            return block.text
    return None


def _diagnose_response(response) -> str:
    """
    Build a human-readable summary of a response that had no usable
    text, so a repeated failure can actually be debugged instead of
    just retried blindly. Surfaces: how many content blocks came back,
    what TYPE each one is (a non-'text' block, e.g. a truncated
    'thinking' block, would explain empty .text without an exception),
    the stop_reason, and token usage (near-exhausted output_tokens with
    an empty answer suggests the model spent its budget on something
    other than the visible answer).
    """
    blocks = response.content or []
    block_types = [getattr(b, "type", type(b).__name__) for b in blocks]
    stop_reason = getattr(response, "stop_reason", "unknown")
    usage = getattr(response, "usage", None)
    usage_str = (f"input_tokens={usage.input_tokens}, output_tokens={usage.output_tokens}"
                 if usage else "usage unavailable")
    return (f"content_blocks={len(blocks)} (types={block_types}), "
            f"stop_reason={stop_reason}, {usage_str}")


def call_claude_with_retry(
    client: Anthropic,
    model: str,
    prompt: str,
    max_tokens: int = 1024,
    retries: int = 2,
    backoff_seconds: float = 2.0,
    tracker=None,
) -> str:
    """
    Call the Anthropic API and return the answer text, retrying on both
    exceptions AND on a "successful" response that has no usable text —
    which does happen occasionally (network hiccups, transient API
    issues) and isn't always an exception. Raises RuntimeError with a
    clear message (including response diagnostics) if every attempt
    fails, instead of letting a bare 'NoneType has no attribute strip'
    crash reach the person.

    If a usage.UsageTracker is passed as `tracker`, records this call's
    token usage on success. Optional and backward-compatible — existing
    callers that don't pass a tracker are unaffected.
    """
    last_error: Exception | None = None
    last_diagnosis: str | None = None

    for attempt in range(1, retries + 2):  # e.g. retries=2 -> attempts 1,2,3
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            text = _extract_text(response)
            if text:
                if tracker is not None:
                    tracker.record(response)
                return text
            last_diagnosis = _diagnose_response(response)
            logger.warning("Attempt %d/%d: API responded but returned no usable text (%s) — retrying.",
                            attempt, retries + 1, last_diagnosis)
        except Exception as exc:
            last_error = exc
            logger.warning("Attempt %d/%d: API call failed (%s) — retrying.",
                            attempt, retries + 1, exc)

        if attempt <= retries:
            time.sleep(backoff_seconds * attempt)  # 2s, then 4s

    if last_error:
        detail = f": {last_error}"
    elif last_diagnosis:
        detail = f" (empty response every time — last attempt: {last_diagnosis})"
    else:
        detail = " (empty response every time)"
    raise RuntimeError(f"Anthropic API call failed after {retries + 1} attempts{detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question over your notes.")
    parser.add_argument("question", nargs="+", help="Your question (no quotes needed for multi-word).")
    parser.add_argument("--verify", action="store_true",
                         help="Fact-check the answer's citations against their actual passages "
                              "(costs one extra API call). Catches claims that carry a real "
                              "citation number but weren't actually derived from that passage.")
    args = parser.parse_args()
    question = " ".join(args.question)

    if not os.path.isdir(CHROMA_PERSIST_DIR):
        logger.error("Vector database not found at %s. Run build_index.py first.", CHROMA_PERSIST_DIR)
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        logger.error("Set ANTHROPIC_API_KEY first: export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    logger.info("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR, settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.get_collection(COLLECTION_NAME)

    logger.info("Retrieving top-%d candidates (dense)...", CANDIDATE_K)
    candidates = retrieve(question, model, collection, top_k=CANDIDATE_K)

    logger.info("Re-ranking %d candidates (query-dependent-k selection)...", len(candidates))
    retrieved = rerank_adaptive(question, candidates)

    if not retrieved:
        print("\nNo relevant chunks found in your notes.\n")
        sys.exit(0)

    prompt = build_prompt(question, retrieved)
    logger.info("Calling Anthropic API...")

    anthropic_client = Anthropic(api_key=api_key)
    tracker = UsageTracker()
    try:
        answer = call_claude_with_retry(anthropic_client, GENERATION_MODEL, prompt, tracker=tracker)
    except RuntimeError as exc:
        logger.error("%s", exc)
        print("\nCouldn't get an answer from the API after retrying. "
              "Your retrieval and context were fine — this was an API-side "
              "issue. Try running the same question again.\n")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(answer.strip())

    citation_check = validate_citations(answer, num_passages=len(retrieved))
    if citation_check["out_of_range"]:
        print(f"\n  ⚠ Model cited passage number(s) {citation_check['out_of_range']} "
              f"which don't exist in what was retrieved — possible citation hallucination.")
    if not citation_check["has_any_citation"]:
        print("\n  ⚠ Answer contains no [n] citation markers — can't verify claim-to-source tracing this time.")

    if args.verify:
        print("\n" + "=" * 70)
        print("VERIFICATION (checking each cited claim against its actual passage)")
        print("=" * 70)
        try:
            issues = verify_answer(question, answer, retrieved, anthropic_client, GENERATION_MODEL, tracker=tracker)
        except Exception as exc:
            print(f"  Verification call failed: {exc}")
        else:
            if not issues:
                print("  ✅ All cited claims are supported by their passages.")
            else:
                print(f"  ⚠ {len(issues)} claim(s) NOT well-supported by their citation:\n")
                for issue in issues:
                    print(f"  CLAIM: {issue['claim']}")
                    print(f"  CITED AS: {issue['cited_as']}")
                    print(f"  ISSUE: {issue['issue']}\n")

    print("\n" + "=" * 70)
    print("SOURCE LEGEND (matches [n] citations in the answer above)")
    print("=" * 70)
    for i, c in enumerate(retrieved, start=1):
        location = f"{c['source_path']}"
        if c.get("heading"):
            location += f"  [{c['heading']}]"
        cited_marker = "cited" if i in citation_check["citations_used"] else "retrieved but not cited"
        print(f"  [{i}] {location}  (chunk #{c['chunk_index']})  — {cited_marker}")

    print("\n" + "=" * 70)
    print(f"RETRIEVED SOURCES (dense + re-ranked, query-dependent-k selected {len(retrieved)})")
    print("=" * 70)
    for i, c in enumerate(retrieved, start=1):
        snippet = c["text"][:200]
        location = f"{c['source_path']}"
        if c.get("heading"):
            location += f"  [{c['heading']}]"
        score_bits = []
        if "rerank_score" in c:
            score_bits.append(f"rerank={c['rerank_score']:.4f}")
        if "distance" in c:
            score_bits.append(f"distance={c['distance']:.4f}")
        score_str = "  ".join(score_bits)
        print(f"\n  [{i}] {score_str}  {location}  (chunk #{c['chunk_index']})")
        print(f"      \"{snippet}{'…' if len(c['text']) > 200 else ''}\"")
    print("\n" + "=" * 70)
    print(f"  {tracker.format_session_summary()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
