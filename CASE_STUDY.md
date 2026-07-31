# RAG Isn't Magic: What Actually Happened When I Measured It

*A case study from building a retrieval-augmented Q&A system over my own course notes.*

## The setup

I built a RAG (retrieval-augmented generation) assistant over my personal
notes — Notion pages and RTF course chapters for AI and Computer
Organization & Architecture. The pipeline is standard: chunk the notes,
embed them, retrieve relevant chunks for a question, generate a cited
answer. What's not standard, or at least not something most RAG
tutorials do, is that every improvement I made was measured before it
shipped — and two of the most confident-sounding decisions in this
project turned out to be wrong when I actually checked.

This is a writeup of both: a hybrid search result that contradicted
what I expected going in, and a real bug that took four wrong theories
to actually find. I think the second story is more useful than the
first, because it's a case study in how *not* to trust a plausible
explanation just because it sounds right.

## Part 1: Hybrid search made things worse, not better

The standard RAG advice is: combine dense vector search (semantic
similarity) with BM25 (keyword matching), merge the results, and you
get the best of both — semantic understanding *and* exact-term
precision. I built this. It was the "obviously correct" upgrade path
after basic dense retrieval was working.

I also built an evaluation harness before shipping it: 34 hand-labeled
questions against my notes, each with a known-correct source document,
scored on recall@1/@3/@5 and mean reciprocal rank (MRR). The idea was
simple — don't assume an "improvement" helped, measure it.

**The result, on a 30-note corpus with genuine topical overlap, after
verifying and correcting my own eval labels first** (an earlier pass
had 4 stale ground-truth answers from before I'd written some of the
notes — worth mentioning because "check your eval set's own accuracy"
turned out to matter as much as checking the retrieval method):

| metric | dense only | hybrid (dense + BM25) |
|---|---|---|
| recall@1 | 88.2% | 82.4% |
| MRR | 0.936 | 0.907 |

Hybrid search made retrieval *worse*. Every single metric.

### Why

BM25 rewards exact keyword overlap, full stop — it has no concept of
whether a document is actually the *best* answer, only whether it
contains the query's words. One concrete failure: a question asking me
to compare "Claude Code, Kimi, and DeepSeek" for my workflow should
have retrieved a dedicated note comparing those three tools. Instead,
hybrid search pulled in a different note — my general AI/ML
roadmap — that happened to *mention* all three tool names in passing.
Dense embeddings correctly ranked the dedicated comparison note higher
(it's semantically about the comparison); BM25's keyword match on the
roadmap note was strong enough to drag the wrong document into the top
result once the two scores got merged.

I confirmed this wasn't noise with a targeted follow-up: I ran the
exact same candidates through the reranker *without* BM25 in the
loop (`dense_rerank`, dense-only candidates through the cross-encoder)
and compared it against the full `hybrid + rerank` pipeline. The
results were **numerically identical** — same recall, same MRR, same
per-question ranks, down to the last decimal. That's about as clean a
signal as you can get that BM25 wasn't contributing anything
measurable, at this corpus size, on this content.

### What I did about it

I removed hybrid search from the live query path. The code is still
in the repository — `hybrid_retrieve()`, `retrieve_bm25()`,
`reciprocal_rank_fusion()` all still exist, still tested, still
callable from the evaluation harness — but `query.py`'s actual
question-answering flow goes straight from dense retrieval to
re-ranking, skipping BM25 entirely. Hybrid search might genuinely help
at a much larger corpus size, where keyword collisions like the one
above become rarer relative to genuinely BM25-favorable cases. I don't
know, because I haven't tested it at that scale — and that's the
honest answer, not "hybrid search doesn't work."

The lesson isn't "don't use hybrid search." It's that "combine two
retrieval methods, more signal must be better" is a hypothesis, not a
fact, and it's cheap to check before you ship it.

## Part 2: A bug hunt in four wrong turns

This is the more interesting story. A real question — "what are the
types of AI agent?" — should have retrieved a note containing exactly
that content. Instead, the assistant said the information wasn't in my
notes. It was. I chased four different explanations before finding the
real one, and each wrong theory looked completely reasonable at the
time.

### Wrong theory #1: query-dependent-k regression

I'd just shipped query-dependent-k — instead of always retrieving a
fixed 5 chunks, the system keeps however many chunks clear a relevance
threshold. My first assumption: the threshold was too strict and
filtered out the correct chunk.

I built a debug command that shows every candidate the dense retriever
considered, along with its re-ranking score and whether it cleared the
threshold. The correct chunk wasn't even *in* the candidate list —
threshold or no threshold, it was never retrieved in the first place.
**Theory disproven, with data, in about two minutes once the right
diagnostic existed.**

### Wrong theory #2: the model hallucinated a plausible answer

A few messages earlier in the session, the same question *had*
produced a detailed, correct-sounding answer with a real citation
attached. My new theory: that earlier answer wasn't actually grounded
in my notes at all — the four-agent-type taxonomy (simple reflex,
model-based, goal-based, utility-based) is extremely standard AI
textbook material, exactly the kind of thing a language model could
produce fluently from its own training data, then attach a
plausible-but-wrong citation to.

This felt right. It also motivated a real feature — an independent
claim-verification step that checks whether a cited passage actually
*supports* the specific claim next to it, not just whether the
citation number is valid. That's a genuine gap: citation-number
validation (which I already had) can't catch "real citation, wrong
justification."

Then I asked to see the actual source file. The four-agent-type
content was right there, verbatim, in the real chapter. **Theory
disproven again** — the earlier answer had been correctly grounded
all along. I'd built a plausible story on partial evidence and stated
it with more confidence than I'd actually verified.

### Wrong theory #3: text extraction was silently dropping content

If the content was really in the file, maybe my RTF-to-text extraction
was losing it before indexing ever saw it. I ran the extraction step
directly and printed the full output.

All 558 words were there. Every section, including the one with the
agent types. **Theory disproven a third time.**

### The real cause: paragraph structure collapse

The extraction library (`striprtf`) renders every RTF paragraph as a
single newline. My chunker only recognized *blank-line* breaks as
paragraph boundaries. Since the source notes don't have blank lines
between bullet points, the entire multi-section chapter collapsed into
one undifferentiated block of text — which then got mechanically
sliced by raw word count once it exceeded the target chunk size, with
zero awareness of where one topic ended and another began.

The proof was in the arithmetic: two chunks summed to exactly 50 more
words than the document's actual unique word count — 50 being my
configured chunk overlap. That's not a coincidence; it's the signature
of "one giant paragraph, sliced blind."

The fix had two parts: promote every line break to a real paragraph
break, and — since RTF has no equivalent of Markdown headers — detect
numbered section titles (`"5. Four Basic Agent Types and Their
Drawbacks"`) via a regex and promote *those* specifically to synthetic
Markdown headers, so the existing structure-aware chunker (built for
`.md` files) could do its job on RTF content too.

I verified this against the real content before calling it fixed:
the same chapter that used to produce 2 muddled, 300+-word chunks now
produces 6 clean, correctly-headed chunks — one per actual section.
Re-running the original question retrieved the right chunk, with the
correct heading breadcrumb, on the first try.

### Why this took four theories

Every one of the first three theories was falsifiable, and I checked
each one against real evidence instead of just picking the most
convenient explanation and moving on. That's the actual point of this
story — not "I found a bug," but that a debugging process which
insists on evidence at every step will eventually converge on the
right answer, even when the first, second, and third plausible
explanations are all wrong. The alternative — accepting theory #2
("it's probably hallucinating") without checking the source file —
would have led me to ship a citation-verification feature to solve a
problem that didn't actually exist, while leaving the real bug
(broken chunking on every RTF file) completely unfixed.

## Smaller findings worth mentioning

**A silent API response bug that looked like flakiness.** Occasional
"empty response" errors from the Anthropic API turned out to have
nothing to do with the network. `response.content[0]` isn't always the
answer text — when extended thinking is active, the first content
block is a `thinking` block, and the actual answer sits at
`content[1]`. Reading index 0 blindly returns nothing on exactly the
harder questions that trigger visible reasoning, which looked
statistically like "sometimes the API just fails" until diagnostic
logging showed the actual block types and the pattern became obvious.

**A junk chunk from a bare chapter-number line.** RTF export
occasionally isolates a line like `"CHAPTER 2"` as its own paragraph,
which — with no real content — becomes a 2-word chunk that wastes an
embedding call and a retrieval slot for zero benefit. Caught via a
minimum-content-word filter, verified against the exact real case that
produced it.

## What this actually demonstrates

Not "I built a RAG app" — plenty of tutorials get you there in an
afternoon. The parts that took real engineering judgment were:

- Building an evaluation harness *before* trusting an "obvious"
  improvement, and being willing to revert a fully-built feature
  (hybrid search) when the numbers said it didn't help.
- Treating my own confident explanations as hypotheses to check, not
  conclusions to defend — three wrong theories in a row, each
  abandoned the moment evidence contradicted it.
- Distinguishing between "the citation number is valid" and "the
  citation actually supports the claim" — a real gap in most RAG
  citation systems, found by almost building a feature to solve the
  wrong problem.

The full project — 20+ Python modules, 111 automated tests, CI on two
Python versions, a documented negative result on hybrid search, and a
verified bug fix with before/after data — is a more honest artifact
than a demo that happens to work once. Measuring things is slower than
assuming they work. It's also the only way to actually know.
