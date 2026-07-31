"""
Evaluation harness for the retrieval step only — no LLM calls, so this
is free and fast to re-run after any change to chunking, embedding, or
retrieval logic.

This is the "turn it into a number" step: instead of eyeballing a few
questions, run the whole eval_set.json and get recall@1/@3/@5 and MRR.
Use this BEFORE and AFTER any retrieval change (structure-aware
chunking, hybrid search, re-ranking, query-dependent-k) to confirm it
actually helped, rather than assuming it did.

Usage:
    python evaluate.py                    # all modes, k=5 (max_k for adaptive)
    python evaluate.py --mode dense       # dense-only, for comparison
    python evaluate.py --mode adaptive    # query-dependent-k only
    python evaluate.py --k 10             # retrieve more candidates / raise adaptive's max_k
    python evaluate.py --file my_set.json # use a different eval set
"""

import argparse
import json
import os
import sys

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from query import (
    retrieve,
    hybrid_retrieve,
    EMBEDDING_MODEL_NAME,
    CHROMA_PERSIST_DIR,
    CORPUS_PATH,
    COLLECTION_NAME,
    CANDIDATE_K,
)
from bm25_store import build_bm25, load_corpus
from rerank import rerank, rerank_adaptive, RERANK_THRESHOLD, MIN_K


def load_eval_set(path: str) -> list:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def source_matches(retrieved_source: str, expected_source: str) -> bool:
    """Match on filename, not full path — expected_source in the eval
    set is just a filename, but retrieved source_path may include
    subfolders (e.g. 'CS Notes/compiler-theory.txt')."""
    return os.path.basename(retrieved_source) == expected_source


def evaluate(eval_set: list, retrieve_fn, k: int) -> dict:
    """retrieve_fn takes (question, top_k) and returns a list of chunk
    dicts — lets this function work identically for dense, hybrid, or
    adaptive (variable-length) modes."""
    results = []
    for item in eval_set:
        question = item["question"]
        expected = item["expected_source"]

        retrieved = retrieve_fn(question, k)
        rank = None
        for i, chunk in enumerate(retrieved, start=1):
            if source_matches(chunk["source_path"], expected):
                rank = i
                break

        results.append({
            "question": question,
            "expected": expected,
            "rank": rank,  # None if not found in top-k
            "top_result": retrieved[0]["source_path"] if retrieved else None,
            "returned_count": len(retrieved),  # for spotting query-dependent-k actually varying
        })

    n = len(results)
    recall_at_1 = sum(1 for r in results if r["rank"] == 1) / n
    recall_at_3 = sum(1 for r in results if r["rank"] is not None and r["rank"] <= 3) / n
    recall_at_5 = sum(1 for r in results if r["rank"] is not None and r["rank"] <= 5) / n
    reciprocal_ranks = [1.0 / r["rank"] if r["rank"] else 0.0 for r in results]
    mrr = sum(reciprocal_ranks) / n
    counts = [r["returned_count"] for r in results]
    avg_k = sum(counts) / n
    min_returned, max_returned = min(counts), max(counts)

    return {
        "results": results,
        "recall_at_1": recall_at_1,
        "recall_at_3": recall_at_3,
        "recall_at_5": recall_at_5,
        "mrr": mrr,
        "n": n,
        "avg_k": avg_k,
        "min_k_seen": min_returned,
        "max_k_seen": max_returned,
    }


def print_report(report: dict, mode: str, k: int) -> None:
    print("=" * 70)
    print(f"PER-QUESTION RESULTS ({mode})")
    print("=" * 70)
    for r in report["results"]:
        status = f"rank {r['rank']}" if r["rank"] else "NOT FOUND in top-k"
        marker = "OK  " if r["rank"] == 1 else ("~~  " if r["rank"] else "MISS")
        print(f"[{marker}] {status:20s} (returned {r['returned_count']})  "
              f"expected={r['expected']:30s} got_top1={r['top_result']}")
        if r["rank"] != 1:
            print(f"       Q: {r['question']}")

    print("\n" + "=" * 70)
    print(f"SUMMARY ({mode}, n={report['n']}, k={k})")
    print("=" * 70)
    print(f"  Recall@1: {report['recall_at_1']:.2%}   (expected source was the #1 result)")
    print(f"  Recall@3: {report['recall_at_3']:.2%}   (expected source was in top 3)")
    print(f"  Recall@5: {report['recall_at_5']:.2%}   (expected source was in top 5)")
    print(f"  MRR:      {report['mrr']:.3f}   (mean reciprocal rank — 1.0 is perfect)")
    print(f"  Chunks returned per question: avg={report['avg_k']:.1f}, "
          f"range=[{report['min_k_seen']}, {report['max_k_seen']}]"
          f"{'  <- varies per question, this is query-dependent-k in action' if report['min_k_seen'] != report['max_k_seen'] else '  (constant — fixed-k mode)'}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality against a question set.")
    parser.add_argument("--file", default="eval_set.json", help="Path to the eval set JSON file.")
    parser.add_argument("--k", type=int, default=5,
                         help="Fixed-k modes: how many to retrieve. Adaptive mode: used as max_k.")
    parser.add_argument("--mode", choices=["dense", "hybrid", "rerank", "dense_rerank", "adaptive", "all"],
                         default="all", help="Which retrieval mode(s) to evaluate. 'all' runs everything and compares.")
    args = parser.parse_args()

    if not os.path.isdir(CHROMA_PERSIST_DIR):
        print(f"Vector database not found at {CHROMA_PERSIST_DIR}. Run build_index.py first.")
        sys.exit(1)

    eval_set = load_eval_set(args.file)
    print(f"Loaded {len(eval_set)} eval question(s) from {args.file}\n")

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR, settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.get_collection(COLLECTION_NAME)

    modes_to_run = ["dense", "hybrid", "rerank", "dense_rerank", "adaptive"] if args.mode == "all" else [args.mode]
    reports = {}

    corpus = None
    bm25 = None
    if any(m in ("hybrid", "rerank") for m in modes_to_run):
        if not os.path.isfile(CORPUS_PATH):
            print(f"Skipping hybrid/rerank modes: no BM25 corpus at {CORPUS_PATH}. Run build_index.py first.")
            modes_to_run = [m for m in modes_to_run if m not in ("hybrid", "rerank")]
        else:
            corpus = load_corpus(CORPUS_PATH)
            bm25 = build_bm25(corpus)

    for mode in modes_to_run:
        if mode == "dense":
            retrieve_fn = lambda q, k: retrieve(q, model, collection, top_k=k)
        elif mode == "hybrid":
            retrieve_fn = lambda q, k, _corpus=corpus, _bm25=bm25: hybrid_retrieve(q, model, collection, _bm25, _corpus, top_k=k)
        elif mode == "dense_rerank":
            # Isolates whether BM25 noise or the cross-encoder itself causes
            # rerank regressions: same rerank step, but candidates come from
            # dense retrieval alone, never touched by BM25.
            def retrieve_fn(q, k):
                candidates = retrieve(q, model, collection, top_k=CANDIDATE_K)
                return rerank(q, candidates, top_k=k)
        elif mode == "adaptive":
            # Query-dependent-k: dense candidates -> cross-encoder -> keep
            # everything above RERANK_THRESHOLD, bounded to [MIN_K, k=max_k].
            def retrieve_fn(q, k):
                candidates = retrieve(q, model, collection, top_k=CANDIDATE_K)
                return rerank_adaptive(q, candidates, threshold=RERANK_THRESHOLD, min_k=MIN_K, max_k=k)
        else:  # rerank (hybrid candidates -> cross-encoder)
            def retrieve_fn(q, k, _corpus=corpus, _bm25=bm25):
                candidates = hybrid_retrieve(q, model, collection, _bm25, _corpus, top_k=CANDIDATE_K)
                return rerank(q, candidates, top_k=k)

        report = evaluate(eval_set, retrieve_fn, k=args.k)
        reports[mode] = report
        print_report(report, mode, args.k)
        print()

    if len(reports) >= 2:
        print("=" * 70)
        print("COMPARISON")
        print("=" * 70)
        mode_names = list(reports.keys())
        header = "  " + "metric".ljust(12) + "".join(m.ljust(14) for m in mode_names)
        print(header)
        for metric in ("recall_at_1", "recall_at_3", "recall_at_5", "mrr"):
            row = "  " + metric.ljust(12) + "".join(f"{reports[m][metric]:.3f}".ljust(14) for m in mode_names)
            print(row)
        avg_row = "  " + "avg_k".ljust(12) + "".join(f"{reports[m]['avg_k']:.1f}".ljust(14) for m in mode_names)
        print(avg_row)
        print("=" * 70)


if __name__ == "__main__":
    main()
