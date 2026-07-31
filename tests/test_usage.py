"""
Tests for usage.py: token/cost tracking, including a realistic
multi-turn simulation matching how chat.py actually uses it.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from usage import UsageTracker
import config


class FakeUsage:
    def __init__(self, i, o):
        self.input_tokens = i
        self.output_tokens = o


class FakeResponse:
    def __init__(self, i, o):
        self.usage = FakeUsage(i, o)


class TestUsageTracker:
    def test_single_call_cost_calculation(self):
        tracker = UsageTracker()
        result = tracker.record(FakeResponse(1000, 500))
        # default pricing: $2/M in, $10/M out -> 1000*2/1e6 + 500*10/1e6 = 0.007
        assert abs(result["cost_usd"] - 0.007) < 1e-9
        assert result["input_tokens"] == 1000
        assert result["output_tokens"] == 500

    def test_cumulative_across_multiple_calls(self):
        tracker = UsageTracker()
        tracker.record(FakeResponse(1000, 500))
        tracker.record(FakeResponse(2000, 1000))
        summary = tracker.session_summary()
        assert summary["call_count"] == 2
        assert summary["input_tokens"] == 3000
        assert summary["output_tokens"] == 1500

    def test_missing_usage_attribute_records_zeros_not_crash(self):
        class NoUsageResponse:
            pass
        tracker = UsageTracker()
        result = tracker.record(NoUsageResponse())
        assert result == {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

    def test_pricing_read_live_from_config_not_frozen(self):
        original = config.CONFIG["pricing"]["input_per_million"]
        try:
            config.CONFIG["pricing"]["input_per_million"] = 999.0
            tracker = UsageTracker()
            result = tracker.record(FakeResponse(1_000_000, 0))
            assert result["cost_usd"] == 999.0
        finally:
            config.CONFIG["pricing"]["input_per_million"] = original

    def test_realistic_two_turn_chat_session(self):
        """Mirrors chat.py's actual usage pattern: turn 1 has no history
        (condensation skipped, no API call), turn 2 has history
        (condensation DOES call the API)."""
        tracker = UsageTracker()

        # Turn 1: only the main generation call happens
        tracker.record(FakeResponse(500, 150))
        assert tracker.call_count == 1

        # Turn 2: condensation call + generation call
        tracker.record(FakeResponse(300, 40))   # condensation
        tracker.record(FakeResponse(600, 80))   # generation
        assert tracker.call_count == 3

        summary = tracker.session_summary()
        assert summary["input_tokens"] == 500 + 300 + 600
        assert summary["output_tokens"] == 150 + 40 + 80

    def test_format_methods_produce_readable_output(self):
        tracker = UsageTracker()
        call_usage = tracker.record(FakeResponse(500, 200))
        line = tracker.format_call_line(call_usage)
        assert "500" in line and "200" in line
        summary_str = tracker.format_session_summary()
        assert "1" in summary_str  # 1 call
