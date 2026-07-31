"""
Verifies that an answer's cited claims are actually SUPPORTED by the
passages they cite — not just that the citation number is real
(validate_citations() in query.py already checks that).

Why this exists: a citation can be structurally valid — a real number
pointing at a real retrieved passage — while the specific claim next
to it didn't actually come from that passage. This happens most with
well-known material (e.g. standard textbook content a model has memorized
from training) where the model can produce a fluent, plausible answer
from its own knowledge and then attach a citation to whatever real
passage happens to be nearby, rather than actually deriving the claim
from it. validate_citations() cannot catch this — it only confirms the
citation NUMBER is in range, not that the passage semantically supports
the claim.

This is a genuinely more expensive check (one extra API call) and is
NOT run by default on every query — it's available on demand (see
chat.py's 'verify' command) for when you want real assurance on a
specific answer, not as standing overhead on every question.
"""

from __future__ import annotations

import re

from anthropic import Anthropic

VERIFY_MODEL_MAX_TOKENS = 1024


def build_verification_prompt(question: str, answer: str, retrieved_chunks: list[dict]) -> str:
    """Build a prompt asking the model to check the answer's claims
    against the actual passages it cited, independent of whatever
    context produced the original answer."""
    context_blocks = "\n\n".join(
        f"[{i}] (source: {c['source_path']}, chunk #{c['chunk_index']})\n{c['text']}"
        for i, c in enumerate(retrieved_chunks, start=1)
    )
    return (
        "You will fact-check an AI-generated answer against the source passages it cited. "
        "This is an independent audit — be skeptical, don't assume the citations are correct "
        "just because they look plausible.\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER TO CHECK:\n{answer}\n\n"
        f"SOURCE PASSAGES (numbered to match the answer's [n] citations):\n{context_blocks}\n\n"
        "For each distinct factual claim in the answer that carries a citation, check whether "
        "the cited passage(s) actually STATE or DIRECTLY SUPPORT that specific claim. A claim is "
        "NOT supported if:\n"
        "- The cited passage is about a related but different topic\n"
        "- The passage doesn't actually contain the specific fact stated\n"
        "- The claim reads like general/textbook knowledge rather than something drawn from "
        "this specific passage\n\n"
        "Respond in EXACTLY this format for each claim that has a problem (skip claims that ARE "
        "well-supported — only report issues):\n\n"
        "CLAIM: <the specific claim from the answer, quoted or closely paraphrased>\n"
        "CITED AS: [n]\n"
        "ISSUE: <brief explanation of why the citation doesn't actually support this claim>\n\n"
        "If every claim in the answer is genuinely well-supported by its citation, respond with "
        "exactly this and nothing else: ALL CLAIMS VERIFIED"
    )


def parse_verification_response(response_text: str) -> list[dict]:
    """
    Parse the CLAIM/CITED AS/ISSUE blocks out of a verification
    response. Returns [] if the model reported everything verified,
    or a list of {claim, cited_as, issue} dicts for each flagged problem.
    """
    if "ALL CLAIMS VERIFIED" in response_text.upper():
        return []

    issues = []
    # Each block: CLAIM: ... \n CITED AS: [n] \n ISSUE: ...
    pattern = re.compile(
        r"CLAIM:\s*(.+?)\s*\n\s*CITED AS:\s*(\[?\d+\]?)\s*\n\s*ISSUE:\s*(.+?)(?=\n\s*CLAIM:|\Z)",
        re.DOTALL,
    )
    for match in pattern.finditer(response_text):
        claim, cited_as, issue = match.groups()
        issues.append({
            "claim": claim.strip(),
            "cited_as": cited_as.strip(),
            "issue": issue.strip(),
        })
    return issues


def verify_answer(
    question: str,
    answer: str,
    retrieved_chunks: list[dict],
    client: Anthropic,
    model: str,
    tracker=None,
) -> list[dict]:
    """
    Run the verification check. Returns a list of flagged issues (empty
    if everything checks out). Raises whatever the underlying API call
    raises — callers should catch this the same way they'd catch any
    other API failure (this module deliberately doesn't retry/degrade
    silently, since a failed verification should be visibly a failure,
    not silently reported as "all clear").

    If a usage.UsageTracker is passed as `tracker`, records this call's
    token usage — verification is a real API call and should count
    toward session cost totals same as any other.
    """
    if not retrieved_chunks:
        return []

    prompt = build_verification_prompt(question, answer, retrieved_chunks)
    response = client.messages.create(
        model=model,
        max_tokens=VERIFY_MODEL_MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    if tracker is not None:
        tracker.record(response)
    text_blocks = [b.text for b in (response.content or []) if getattr(b, "type", None) == "text" and getattr(b, "text", None)]
    response_text = text_blocks[0] if text_blocks else ""
    return parse_verification_response(response_text)
