"""
Loads notes, chunks them, and embeds them into a Chroma collection —
but ONLY re-embeds chunks belonging to files that actually changed
since the last run. Chunking is cheap (pure text processing) so it
still happens for every file every time; embedding is the expensive
step (a neural network forward pass per chunk), so that's the part
incremental indexing skips for unchanged files.

    python build_index.py          # incremental (default)
    python build_index.py --full   # force a full rebuild from scratch

A full rebuild happens automatically (not just on --full) whenever:
  - this is the first-ever build (no manifest file yet), or
  - the Chroma collection is missing (e.g. chroma_db/ got deleted).
Both cases mean there's nothing sensible to diff against, so a full
rebuild is the only correct option.

If you ever change chunking logic itself (edit chunker.py), old chunks
for unchanged files would be stale even though the source file's hash
didn't change — run with --full after any chunking-logic change to be
safe.
"""

import argparse
import logging
import os

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from chunker import chunk_text
from ingest import load_file_texts
from bm25_store import CorpusEntry, save_corpus, CORPUS_FILENAME
from index_manifest import MANIFEST_FILENAME, compute_hash, load_manifest, save_manifest, diff_manifest
from config import CONFIG

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDING_MODEL_NAME = CONFIG["embedding"]["model_name"]  # ~80MB, runs fine on 8GB M2 (N1)
CHROMA_PERSIST_DIR = os.path.join(_BASE_DIR, "chroma_db")
CORPUS_PATH = os.path.join(_BASE_DIR, CORPUS_FILENAME)
MANIFEST_PATH = os.path.join(_BASE_DIR, MANIFEST_FILENAME)
COLLECTION_NAME = CONFIG["index"]["collection_name"]
BATCH_SIZE = CONFIG["index"]["batch_size"]


def _embed_and_add(collection, model: SentenceTransformer, chunks: list) -> None:
    """Embed a list of Chunk objects in batches and add them to the collection."""
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        texts = [c.text for c in batch]
        ids = [f"{c.source_path}::{c.chunk_index}" for c in batch]
        metadatas = [
            {"source_path": c.source_path, "chunk_index": c.chunk_index, "heading": c.heading or ""}
            for c in batch
        ]
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        collection.add(embeddings=embeddings.tolist(), documents=texts, ids=ids, metadatas=metadatas)
        logger.info("  Embedded batch %d/%d", i // BATCH_SIZE + 1, (len(chunks) - 1) // BATCH_SIZE + 1)


def build_index(force_full: bool = False) -> None:
    logger.info("Reading notes/ ...")
    texts = load_file_texts()
    if not texts:
        logger.error("No files found — nothing to index.")
        return

    current_hashes = {path: compute_hash(text) for path, text in texts.items()}

    # Chunking is cheap — always do it for every file, so BM25's corpus
    # (which needs the full current chunk set regardless) is trivial to
    # rebuild, and so the incremental path has ready-made chunks for
    # whichever files turn out to be new/changed.
    chunks_by_file = {path: chunk_text(text, source_path=path) for path, text in texts.items()}
    all_chunks = [c for chunks in chunks_by_file.values() for c in chunks]
    logger.info("Chunked %d file(s) into %d chunk(s) total.", len(texts), len(all_chunks))

    old_manifest = load_manifest(MANIFEST_PATH)

    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR, settings=ChromaSettings(anonymized_telemetry=False))
    try:
        collection = client.get_collection(COLLECTION_NAME)
        collection_exists = True
    except Exception:
        collection_exists = False

    do_full = force_full or not old_manifest or not collection_exists
    chunks_to_embed = []

    if do_full:
        reason = ("--full flag" if force_full else
                   "no previous index found" if not old_manifest else
                   "Chroma collection missing")
        logger.info("Doing a FULL rebuild (%s).", reason)
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        # sentence-transformer embeddings are trained for cosine similarity,
        # so use that instead of Chroma's default L2 distance.
        collection = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
        chunks_to_embed = all_chunks

    else:
        new_or_changed, deleted, unchanged = diff_manifest(old_manifest, current_hashes)

        if not new_or_changed and not deleted:
            logger.info("No changes detected — index already up to date "
                        "(%d file(s), %d chunk(s)). Nothing to embed.",
                        len(unchanged), len(all_chunks))
        else:
            logger.info("Incremental update: %d new/changed file(s), %d deleted file(s), %d unchanged.",
                        len(new_or_changed), len(deleted), len(unchanged))
            affected_paths = sorted(set(new_or_changed) | set(deleted))
            if affected_paths:
                collection.delete(where={"source_path": {"$in": affected_paths}})
                logger.info("Removed stale chunks for %d affected file(s) from the index.", len(affected_paths))
            chunks_to_embed = [c for path in new_or_changed for c in chunks_by_file.get(path, [])]

    if chunks_to_embed:
        logger.info("Loading embedding model '%s' (downloads ~80MB on first run)...", EMBEDDING_MODEL_NAME)
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info("Embedding %d chunk(s)...", len(chunks_to_embed))
        _embed_and_add(collection, model, chunks_to_embed)
    else:
        logger.info("No chunks needed embedding this run.")

    logger.info("Index now has %d chunk(s) total, persisted at %s", collection.count(), CHROMA_PERSIST_DIR)

    # BM25 corpus always reflects the full current chunk set — rebuilding
    # it is cheap (no embedding involved, just text + metadata), so no
    # need for incremental logic here even though the dense side is
    # incremental.
    corpus_entries = [
        CorpusEntry(id=f"{c.source_path}::{c.chunk_index}", text=c.text,
                    source_path=c.source_path, chunk_index=c.chunk_index, heading=c.heading)
        for c in all_chunks
    ]
    save_corpus(corpus_entries, CORPUS_PATH)
    logger.info("BM25 corpus (%d entries) saved to %s", len(corpus_entries), CORPUS_PATH)

    save_manifest(MANIFEST_PATH, current_hashes)
    logger.info("Manifest saved to %s", MANIFEST_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or update the notes index.")
    parser.add_argument("--full", action="store_true",
                         help="Force a full rebuild instead of incremental update.")
    args = parser.parse_args()
    build_index(force_full=args.full)
