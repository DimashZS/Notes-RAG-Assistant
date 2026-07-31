# RAG assistant over my notes

A retrieval-augmented Q&A system over personal notes: dense retrieval,
cross-encoder re-ranking, cited answers, multi-turn conversation with
persistent sessions, live Notion sync, direct file upload, and a full
web UI with AI-generated flashcards and quizzes. Built incrementally
with an eval harness proving each addition actually helped (or
didn't) — see **[`CASE_STUDY.md`](CASE_STUDY.md)** for the two most
interesting findings: a hybrid-search improvement that turned out to
hurt retrieval, and a real bug that took four wrong theories to
actually find.

150 automated tests, CI on Python 3.9 and 3.12, config-driven tuning,
and per-session cost tracking — see [`what actually shipped`](#what-actually-shipped-and-why) below for what's real vs. what's still a known gap.

## 0. Get your notes into `notes/`

Two options — pick one, or mix both:

### Option A: Live Notion sync (recommended if your notes live in Notion)

```bash
export NOTION_API_KEY=secret_...   # from notion.so/my-integrations
python notion_sync.py
```

One-time setup: create an internal integration at
notion.so/my-integrations, copy its secret, then open each page (or
top-level workspace page) you want synced → **"..." → Connections** →
add your integration. Only pages explicitly shared this way are
visible to the API.

Re-run `python notion_sync.py` any time your notes change — it only
re-fetches pages whose `last_edited_time` actually changed, and
removes local files for pages no longer shared with the integration.

### Option B: Manual export

`ingest.py` reads three file types, mixed freely in `notes/`
(subfolders are fine):

- **`.md`** — Notion export: **Settings & members → Export all
  workspace content** → format **Markdown & CSV** → unzip into `notes/`.
- **`.txt`** / **`.rtf`** — plain text or rich text, drop in directly.
- **`.pdf`** — text extracted via pdfplumber. Works for PDFs with a
  real text layer; scanned/image-only PDFs get skipped with a warning
  (needs OCR, out of scope here).

### Option C: Upload or write directly in the web UI

No file management needed at all — `streamlit run app.py`, then use
the **"➕ Add source"** panel to either upload a file directly
(`.md`/`.txt`/`.rtf`/`.pdf`) or type/paste a note as text. Either way
it's saved as a real file in `notes/` and incrementally re-indexed on
the spot — same pipeline as everything else, no special-casing.

## 1. Install dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt          # to run the assistant
pip install -r requirements-dev.txt      # add this too if you want to run the test suite
```

## 1b. Run the test suite (optional, but recommended before trusting any change)

```bash
pytest
```

150 tests covering chunking (including the real RTF bug that motivated
the pseudo-header fix below), incremental indexing's diff logic,
query-dependent-k selection, BM25, Notion sync's full create/edit/
delete lifecycle, citation-verification parsing, multi-turn
condensation, persistent session save/load/search, cost tracking,
config wiring, note-taking (both typed and uploaded), and flashcard/
quiz generation + review state machines — all against fakes/mocks, no
network calls, no API costs, runs in well under a minute. Every test
here reproduces something that was originally a one-off ad-hoc check
during development; formalizing them means any future change gets
automatically re-verified instead of relying on remembering to
re-test by hand. CI (`.github/workflows/tests.yml`) runs this suite
on every push, on Python 3.9 and 3.12.

## 2. Sanity-check chunking (no embeddings, no cost)

```bash
python ingest.py
```

## 3. Build the index

```bash
python build_index.py
```

**Incremental by default** — after the first run, only files that
actually changed get re-embedded (tracked via `index_manifest.json`).
Use `--full` to force a complete rebuild (needed after editing
`chunker.py` itself, since that changes what "the same file" produces
even if the source hasn't changed).

## 4. Ask questions — three ways

**Single question, scriptable:**
```bash
export ANTHROPIC_API_KEY=sk-ant-...
python query.py "What did I write about LR(0) items?"
```

**Multi-turn conversation** (follow-ups like "what about the second
one?" resolve correctly against prior turns), with every turn
auto-saved so nothing is lost on a crash:
```bash
python chat.py                              # start a new session
python chat.py --resume                     # continue your most recent one
python chat.py --resume-id <id>             # continue a specific one — see the 'sessions' command
```
In-chat commands: `sources` (what was kept), `debug` (every candidate
and its score, including filtered-out ones), `verify` (fact-check the
last answer's citations against their actual passages), `usage`
(cumulative token/cost total for the session), `sessions` (list past
conversations), `search <keyword>` (find one by content).

**Web UI:**
```bash
streamlit run app.py
```
Three-panel layout: **Materials** (sidebar) — indexed sources list,
add-a-source (upload a file or write one directly), reindex/Notion
sync buttons. **Chat** (center) — same pipeline as above, with
clickable `[n]` citations that jump to their source card. **Studio**
(right) — icon-launched tools: 🗂️ **Flashcards** and 🧪 **Test**
(multiple-choice quiz), both generated on demand from any indexed
file via one API call, then reviewed entirely locally. Session cost
and indexed-chunk count show as small fixed badges in the bottom
corners; thumbs up/down on every answer logs to `feedback.jsonl`
(`feedback.py`'s `negative_feedback_as_eval_candidates()` reshapes the
down-votes into ready-to-verify rows for `eval_set.json`).

All three share the same tested pipeline underneath — nothing is
duplicated between them.

## 5. Check retrieval quality

```bash
python evaluate.py
```

Runs `eval_set.json` (34 questions with known-correct sources) through
dense / hybrid / rerank / dense+rerank and reports recall@1, @3, @5,
and MRR for each — a real number for "did that change help," not a
guess. Use `--mode dense|hybrid|rerank|dense_rerank` to isolate one.

**Honest caveat**: `eval_set.json` as shipped here is the *synthetic*
question set used while building this against placeholder notes — it
won't resolve against a real corpus (the filenames it expects won't
exist). The hybrid-search and rerank findings in
[`CASE_STUDY.md`](CASE_STUDY.md) come from a corrected version of this
file run against real content; regenerating a fresh eval set for
*your* notes (by hand, or via `feedback.py`'s down-vote-to-candidate
helper once you've used the app for a while) is a natural first step
after getting this running.

## Architecture

```
notes/ ──┬── notion_sync.py (live) ──┐
         ├── web UI upload/write ────┤
         └── manual export ──────────┴──► ingest.py ──► chunker.py (structure-aware,
                                                          splits on Markdown headers first)
                                                              │
                                                              ▼
                                                        build_index.py
                                                     (incremental — only
                                                      re-embeds changed files)
                                                          │         │
                                                    chroma_db/   bm25_corpus.json
                                                     (dense)      (kept for eval
                                                                   comparisons)
                                                              │
              query.py / chat.py / app.py ──► retrieve() ──► rerank() (cross-encoder)
                                                              │
                                                    build_prompt() — citation +
                                                    synthesis + structure rules
                                                              │
                                                    Anthropic API (with retry +
                                                    response-diagnostic logging,
                                                    usage.py tracks cost per call)
                                                              │
                                                     cited, grounded answer

config.py / config.yaml ── single source of truth for tunable constants,
                            read by chunker.py, rerank.py, query.py,
                            build_index.py, chat.py, usage.py

sessions.py ── chat.py auto-saves every turn to chat_sessions/*.json;
               list/search/resume a past conversation across process restarts

flashcards.py / quiz.py ── generate from any indexed file's real content
                            (one API call), reviewed via a pure, independently
                            tested state machine (no further API calls)
```

## What actually shipped, and why

Every one of these was added because a measured problem showed up, not
speculatively:

- **Structure-aware chunking** — splits on Markdown headers before
  falling back to word-count chunking, so a chunk never silently
  blends two unrelated sections.
- **Hybrid search (BM25 + dense, RRF-merged)** — built, tested,
  **and retired from the default path**. On this corpus size it
  consistently *reduced* recall@1 (BM25 rewards exact keyword overlap
  regardless of actual relevance); `hybrid_retrieve()` stays in
  `query.py` for future re-evaluation at larger scale, but `query.py`'s
  default flow is dense → rerank.
- **Cross-encoder re-ranking** — retrieves a wide candidate pool,
  re-scores with a query-passage-joint model, keeps the true top 5.
  Directionally better MRR than dense alone; not a guaranteed win on
  every single question (see `eval_set.json`'s honest failure cases).
- **Precise, validated citations** — every claim gets a `[n]` marker
  tied to a specific retrieved passage; `validate_citations()` checks
  for hallucinated citation numbers and passages that were retrieved
  but never actually used.
- **Incremental indexing** — hashes each file's extracted text;
  unchanged files never get re-embedded.
- **Retry + real diagnostics on API calls** — a real bug was caught
  this way: `response.content[0]` isn't always the answer text (a
  `thinking` block can come first), which looked like random API
  flakiness until diagnostic logging showed the actual content block
  types.
- **Multi-turn chat** — follow-up questions get condensed into a
  standalone form for retrieval, while the original phrasing (plus
  history) still reaches generation for natural continuity.
- **Query-dependent-k** — `rerank_adaptive()` keeps every candidate
  scoring above a relevance threshold (bounded to a min/max range)
  instead of always returning a fixed count, so a narrow question
  doesn't get padded with irrelevant chunks and a broad one isn't
  artificially capped.
- **Claim verification (`verify.py`)** — a separate, on-demand audit
  step (the `verify` command in `chat.py`, or `--verify` in `query.py`)
  that checks whether each cited claim is actually supported by its
  passage — not just whether the citation number is real.
  `validate_citations()` alone can't catch this: it verifies citation
  numbers are in range, not that the passage semantically supports the
  claim next to it. Built after finding a case where a plausible,
  well-cited-looking answer turned out to rest on a chunk that had been
  diluted by an RTF chunking bug (see below) — the citation was
  structurally valid, but investigation showed the underlying chunk
  needed fixing, not the claim itself.
- **RTF pseudo-header detection (`ingest.py`)** — RTF files render each
  line as a single `\n`, which collapsed whole bullet-heavy chapters
  into one undifferentiated blob that then got sliced by raw word
  count, blending unrelated sections into the same chunk. Fixed by (1)
  promoting line breaks to real paragraph breaks, and (2) detecting
  numbered section-title lines (e.g. `"5. Four Basic Agent Types"`) and
  promoting them to real Markdown headers, so structure-aware chunking
  works for RTF too, not just `.md`.
- **Config file (`config.yaml`)** — every tunable constant that used
  to be scattered across 5 modules now has one source of truth, with
  a safe-defaults fallback if the file is missing or a key is absent.
  Existing imports elsewhere (`from rerank import RERANK_THRESHOLD`)
  keep working unchanged — only *where* the value comes from changed.
- **Cost tracking (`usage.py`)** — per-call and cumulative-session
  token/cost totals, wired into every interface. Pricing lives in
  `config.yaml` (not hardcoded) specifically because Anthropic's
  rates change over time — check that section is current before
  trusting the numbers.
- **Persistent chat sessions (`sessions.py`)** — every `chat.py` turn
  auto-saves, not just on exit; `--resume`, `sessions`, and
  `search <keyword>` bring back a past conversation (including its
  usage-cost history) across process restarts.
- **Feedback loop (`feedback.py`)** — thumbs up/down on every web-UI
  answer, logged to `feedback.jsonl`, with a helper that reshapes
  down-votes into candidate rows for a *real* eval set grown from
  actual usage, not just hand-written synthetic questions.
- **Direct note creation and file upload (`notes_editor.py`)** — add a
  source without touching Notion or a terminal: type/paste a note, or
  upload a file directly in the web UI. Both go through the identical
  ingest/chunk/embed pipeline as anything else.
- **Flashcards and quiz (`flashcards.py`, `quiz.py`)** — generate a
  study deck or multiple-choice quiz from any indexed file's real
  content (one API call), then review it via a pure, independently
  tested state machine — no further API calls, no hidden coupling to
  Streamlit.

## Known limitations / honest gaps

- No OCR for scanned PDFs.
- A handful of eval questions fail consistently across every mode
  (VCORE weight vs. string tension, swimming vs. campus facilities,
  HSK listening vs. vocabulary) — genuinely ambiguous cases where two
  notes legitimately overlap, not a retrieval bug.
- `notion_sync.py` doesn't inline database/table content, only regular
  pages — a database-heavy Notion workspace would need more work.
- No image/embed/table block content extraction from Notion (text
  content only).
- The fixed-corner cost/chunk-count badges in the web UI use
  `position: fixed` CSS, positioned to avoid Streamlit's own floating
  chat-input bar — this works in testing but hasn't been checked
  across every Streamlit version/viewport size.

## Project structure

```
config.yaml, config.py       tunable constants (single source of truth)
ingest.py, chunker.py        read notes, split into structure-aware chunks
build_index.py               embed + index (incremental)
index_manifest.py            file-hash diffing for incremental builds
bm25_store.py                keyword search (kept for eval, not the live path)
rerank.py                    cross-encoder re-ranking, fixed-k and query-dependent-k
query.py                     single-shot CLI + shared retrieval/generation logic
chat.py                      multi-turn CLI, session persistence, in-chat commands
sessions.py                  chat session save/load/list/search
verify.py                    independent citation-claim verification
usage.py                     token/cost tracking
notes_editor.py              in-app note creation + file upload
notion_sync.py               live Notion → local .md sync
feedback.py                  thumbs up/down logging
flashcards.py, quiz.py       AI-generated study tools (generation + pure review state machines)
app.py                       Streamlit web UI, wires everything above together
evaluate.py, eval_set.json   retrieval-quality measurement
tests/                       150 tests, one file per module above
.github/workflows/tests.yml  CI — runs the suite on Python 3.9 and 3.12
CASE_STUDY.md                the hybrid-search and RTF-bug write-up
```

## License

MIT — see [`LICENSE`](LICENSE).
