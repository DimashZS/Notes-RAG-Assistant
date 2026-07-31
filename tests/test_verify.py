"""
Tests for verify.py: parsing the claim-verification response format.
Includes a reconstruction of the exact real case that motivated this
feature (a plausible-sounding claim whose citation didn't actually
support it).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verify import parse_verification_response, build_verification_prompt


class TestParseVerificationResponse:
    def test_all_clear_response(self):
        assert parse_verification_response("ALL CLAIMS VERIFIED") == []
        assert parse_verification_response("  all claims verified  ") == []

    def test_single_flagged_issue(self):
        response = (
            "CLAIM: There are four basic types of AI agents\n"
            "CITED AS: [1]\n"
            "ISSUE: Passage [1] discusses environment properties, not agent architectures."
        )
        issues = parse_verification_response(response)
        assert len(issues) == 1
        assert issues[0]["cited_as"] == "[1]"
        assert "environment properties" in issues[0]["issue"]

    def test_multiple_issues(self):
        response = (
            "CLAIM: The control unit has four inputs\n"
            "CITED AS: [2]\n"
            "ISSUE: Passage 2 only mentions three inputs.\n\n"
            "CLAIM: DMA needs no CPU involvement at all\n"
            "CITED AS: [4]\n"
            "ISSUE: Passage 4 says the CPU IS involved at start and end."
        )
        issues = parse_verification_response(response)
        assert len(issues) == 2
        assert issues[0]["cited_as"] == "[2]"
        assert issues[1]["cited_as"] == "[4]"


class TestBuildVerificationPrompt:
    def test_includes_source_passages_and_instructions(self):
        chunks = [{"source_path": "a.txt", "chunk_index": 0, "text": "Some passage content."}]
        prompt = build_verification_prompt("What is X?", "X is Y [1].", chunks)
        assert "a.txt" in prompt
        assert "Some passage content." in prompt
        assert "ALL CLAIMS VERIFIED" in prompt
        assert "X is Y [1]." in prompt
