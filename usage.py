"""
Tracks token usage and estimated cost across API calls in a session.

Pricing is read from config.yaml's `pricing` section, NOT hardcoded
here — Anthropic's pricing changes over time (e.g. Sonnet 5's
introductory rate is scheduled to expire), so update config.yaml when
rates change rather than editing this file.

This produces an ESTIMATE, not a bill — it doesn't account for prompt
caching, batch API discounts, or any pricing tier your account might
actually be on. Treat it as a rough session-level cost signal, not an
invoice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import CONFIG


@dataclass
class UsageTracker:
    """Accumulates token usage across however many API calls happen
    during a session (a whole chat.py session, a whole Streamlit
    browser session, or just the one call query.py makes)."""

    input_tokens: int = 0
    output_tokens: int = 0
    call_count: int = 0

    def record(self, response) -> dict:
        """
        Record usage from an Anthropic API response object. Returns a
        dict describing just THIS call's usage/cost (not the running
        total) so it can be shown immediately alongside the answer.

        Safe to call with a response that has no .usage attribute (or
        a fake response in tests) — records zeros rather than raising,
        since a tracking failure should never break the actual answer
        the person is waiting for.
        """
        usage = getattr(response, "usage", None)
        input_t = getattr(usage, "input_tokens", 0) or 0
        output_t = getattr(usage, "output_tokens", 0) or 0

        self.input_tokens += input_t
        self.output_tokens += output_t
        self.call_count += 1

        return {
            "input_tokens": input_t,
            "output_tokens": output_t,
            "cost_usd": self._cost(input_t, output_t),
        }

    def _cost(self, input_tokens: int, output_tokens: int) -> float:
        pricing = CONFIG.get("pricing", {})
        input_rate = pricing.get("input_per_million", 0.0)
        output_rate = pricing.get("output_per_million", 0.0)
        return (input_tokens / 1_000_000) * input_rate + (output_tokens / 1_000_000) * output_rate

    def session_summary(self) -> dict:
        """Cumulative totals across every call recorded so far."""
        return {
            "call_count": self.call_count,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_cost_usd": self._cost(self.input_tokens, self.output_tokens),
        }

    def format_call_line(self, call_usage: dict) -> str:
        """One-line summary of a single call's usage, e.g. after an answer."""
        return (f"~{call_usage['input_tokens']:,} in + {call_usage['output_tokens']:,} out tokens, "
                f"~${call_usage['cost_usd']:.4f}")

    def format_session_summary(self) -> str:
        """Multi-line cumulative summary for a whole session."""
        s = self.session_summary()
        return (f"Session: {s['call_count']} API call(s), "
                f"{s['input_tokens']:,} input + {s['output_tokens']:,} output tokens total, "
                f"~${s['total_cost_usd']:.4f} estimated "
                f"(pricing: ${CONFIG['pricing']['input_per_million']}/M in, "
                f"${CONFIG['pricing']['output_per_million']}/M out — verify this is still current)")
