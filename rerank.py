"""
Re-ranking: takes a wider set of candidates from hybrid search and
re-scores them with a cross-encoder, then selects how many to actually
keep for generation.

Why re-ranking is a separate step from retrieval: dense embeddings and
BM25 both score the QUERY and the DOCUMENT independently, then compare
those two representations (a "bi-encoder" approach) — fast enough to
run over an entire corpus, but the model never actually sees the query
and document together. A cross-encoder does the opposite: it takes the
(query, document) pair as joint input and outputs a single relevance
score for that exact pair. That's much more accurate, but far too slow
to run over a whole corpus — which is why the pattern is: cheap
retrieval narrows thousands of chunks to ~20 candidates, then the
expensive but precise cross-encoder re-scores just those 20.

Two selection strategies on top of the same scores:
  - select_top_k(): always return exactly k (the original approach).
  - select_by_threshold(): QUERY-DEPENDENT k — keep every candidate
    whose score clears a relevance threshold, instead of always
    returning a fixed count. A narrow factual question might only have
    1-2 chunks that are actually relevant; a broad question might
    legitimately need 8. Real query logs from this project showed
    rerank scores ranging from +8.6 (clearly relevant) down to -9.8
    (clearly not) — negative scores were consistently the wrong
    chunks in every real test — which is what the default threshold
    below is based on.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 — small (~90MB), fast on
CPU, and specifically trained for exactly this query-passage relevance
task (trained on the MS MARCO passage ranking dataset).
"""

from __future__ import annotations

import logging

from config import CONFIG

logger = logging.getLogger(__name__)

RERANK_MODEL_NAME = CONFIG["rerank"]["model_name"]

# Query-dependent-k defaults. RERANK_THRESHOLD=0.0 is a starting point
# based on real query logs (see module docstring) — tune it once you
# have eval numbers comparing fixed-k vs. threshold-based selection on
# YOUR corpus, not just this default.
RERANK_THRESHOLD = CONFIG["rerank"]["threshold"]
MIN_K = CONFIG["rerank"]["min_k"]   # always keep at least this many candidates, even if none clear the threshold —
                                     # some grounding beats none, unless the top score itself is very low.
MAX_K = CONFIG["rerank"]["max_k"]   # hard cap even if many candidates clear the threshold, to bound context size/cost.

_cross_encoder = None  # lazy-loaded singleton, avoids reloading per query


def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        logger.info("Loading cross-encoder '%s' (downloads ~90MB on first run)...", RERANK_MODEL_NAME)
        _cross_encoder = CrossEncoder(RERANK_MODEL_NAME)
    return _cross_encoder


def score_candidates(question: str, candidates: list[dict]) -> list[dict]:
    """
    Re-score ALL candidates with the cross-encoder and return them
    sorted descending by rerank_score — no truncation. Both
    select_top_k() and select_by_threshold() build on this, so the
    scoring itself never depends on which selection strategy is used.

    Falls back to returning candidates unchanged (original order, no
    rerank_score key added) if the cross-encoder can't be loaded —
    e.g. no network access — so a model-download hiccup degrades
    gracefully instead of crashing the whole query.
    """
    if not candidates:
        return []

    try:
        model = _get_cross_encoder()
    except Exception as exc:
        logger.warning("Could not load cross-encoder (%s) — skipping re-ranking, "
                        "using retrieval order instead.", exc)
        return list(candidates)

    pairs = [(question, c["text"]) for c in candidates]
    scores = model.predict(pairs)

    scored = []
    for candidate, score in zip(candidates, scores):
        entry = dict(candidate)
        entry["rerank_score"] = round(float(score), 4)
        scored.append(entry)

    scored.sort(key=lambda c: c["rerank_score"], reverse=True)
    return scored


def select_top_k(scored: list[dict], top_k: int) -> list[dict]:
    """Fixed-k selection — always return exactly top_k (or fewer, if
    there aren't that many candidates). This is the original behavior,
    kept for evaluate.py's fixed-k comparisons and anywhere a stable,
    predictable count is wanted."""
    return scored[:top_k]


def select_by_threshold(
    scored: list[dict],
    threshold: float = RERANK_THRESHOLD,
    min_k: int = MIN_K,
    max_k: int = MAX_K,
) -> list[dict]:
    """
    Query-dependent-k selection: keep every candidate whose rerank_score
    is >= threshold, bounded to [min_k, max_k].

    - If MORE than max_k clear the threshold, keep only the best max_k
      (scored is already sorted descending, so this is just a slice).
    - If FEWER than min_k clear the threshold (including zero), keep
      the top min_k anyway — always returning SOME context is better
      than returning none, unless the caller specifically wants strict
      thresholding with no floor.
    - Requires scores to exist (i.e. scored came from score_candidates()
      succeeding, not its no-cross-encoder fallback) — if 'rerank_score'
      is missing, falls back to a plain top-max_k selection instead of
      raising, since there's no threshold to apply without scores.
    """
    if not scored:
        return []

    if "rerank_score" not in scored[0]:
        logger.warning("No rerank_score present (cross-encoder unavailable) — "
                        "falling back to top-%d instead of threshold selection.", max_k)
        return scored[:max_k]

    above_threshold = [c for c in scored if c["rerank_score"] >= threshold]

    if len(above_threshold) >= min_k:
        return above_threshold[:max_k]
    else:
        # Not enough cleared the threshold — fall back to the best min_k
        # regardless of score, so the answer still has some grounding.
        return scored[:min_k]


def rerank(question: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Backward-compatible fixed-k rerank: score everything, keep exactly
    top_k. Equivalent to select_top_k(score_candidates(...), top_k)."""
    return select_top_k(score_candidates(question, candidates), top_k)


def rerank_adaptive(
    question: str,
    candidates: list[dict],
    threshold: float = RERANK_THRESHOLD,
    min_k: int = MIN_K,
    max_k: int = MAX_K,
) -> list[dict]:
    """Query-dependent-k rerank: score everything, keep however many
    clear the relevance threshold (bounded to [min_k, max_k])."""
    scored = score_candidates(question, candidates)
    return select_by_threshold(scored, threshold=threshold, min_k=min_k, max_k=max_k)
