"""
Tests for ingest.py: text-file encoding fallback, and the RTF fix
(paragraph-break promotion + numbered-section pseudo-header detection)
that resolved a real bug where dense, bullet-heavy RTF chapters
collapsed into one undifferentiated blob and got sliced by raw word
count instead of topic boundaries.
"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingest import read_text_file, load_file_texts, _RTF_PSEUDO_HEADER_RE
from chunker import chunk_text


class TestReadTextFile:
    def test_reads_utf8(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("Hello world with unicode: café")
            path = f.name
        try:
            assert read_text_file(path) == "Hello world with unicode: café"
        finally:
            os.remove(path)

    def test_falls_back_on_latin1(self):
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as f:
            f.write("café".encode("latin-1"))
            path = f.name
        try:
            result = read_text_file(path)
            assert "caf" in result  # should decode without crashing
        finally:
            os.remove(path)


class TestRtfPseudoHeaderPattern:
    """Regression tests using the exact real section headers from the
    bug that motivated this feature."""

    def test_matches_real_section_headers(self):
        real_headers = [
            "11. Fundamental Definitions",
            "2. Rationality vs. Perfection",
            "3. The PEAS Description",
            "4. Properties of Task Environments",
            "5. Four Basic Agent Types and Their Drawbacks",
            "6. Learning Agents",
        ]
        for h in real_headers:
            assert _RTF_PSEUDO_HEADER_RE.match(h), f"should match: {h!r}"

    def test_does_not_match_ordinary_content_lines(self):
        non_headers = [
            "Agent: Anything that perceives its environment through sensors.",
            "Major Drawback: Extremely limited intelligence.",
            "Simple Reflex Agent: Acts only on the current percept.",
        ]
        for line in non_headers:
            assert not _RTF_PSEUDO_HEADER_RE.match(line), f"should NOT match: {line!r}"


class TestRtfChunkingFix:
    """End-to-end regression test: reconstructed real Chapter 2 content
    (the exact case that exposed the bug) must now split into separate,
    correctly-headed, topically-pure chunks instead of one blob sliced
    by raw word position."""

    REAL_CONTENT = (
        "CHAPTER 2\n"
        "11. Fundamental Definitions\n"
        "You must be able to define these core terms accurately:\n"
        "Agent: Anything that perceives its environment through sensors and acts upon it through actuators.\n"
        "2. Rationality vs. Perfection\n"
        "A Rational Agent is one that selects an action expected to maximize its performance measure.\n"
        "3. The PEAS Description\n"
        "Identifying the task environment using the PEAS framework is a frequent exam task.\n"
        "4. Properties of Task Environments\n"
        "Fully vs. Partially Observable: Does the agent see the entire state of the world?\n"
        "5. Four Basic Agent Types and Their Drawbacks\n"
        "Simple Reflex Agent: Acts only on the current percept, ignoring history.\n"
        "Major Drawback: Extremely limited intelligence; it fails in partially observable environments.\n"
        "6. Learning Agents\n"
        "A learning agent is divided into four conceptual components: Learning Element, Performance Element."
    )

    def _extract_and_chunk(self, raw_text):
        """Simulate exactly what read_rtf_file() does after striprtf,
        without needing an actual .rtf binary file."""
        import re
        text = re.sub(r'\n(?!\n)', '\n\n', raw_text)
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if _RTF_PSEUDO_HEADER_RE.match(line.strip()):
                lines[i] = f"## {line.strip()}"
        text = "\n".join(lines)
        return chunk_text(text.strip(), "CHAPTER 2 (AI).rtf")

    def test_agent_types_and_environment_properties_end_up_in_separate_chunks(self):
        chunks = self._extract_and_chunk(self.REAL_CONTENT)
        agent_types_chunk = next((c for c in chunks if "Simple Reflex Agent" in c.text), None)
        env_props_chunk = next((c for c in chunks if "Fully vs. Partially Observable" in c.text), None)
        assert agent_types_chunk is not None
        assert env_props_chunk is not None
        assert agent_types_chunk.chunk_index != env_props_chunk.chunk_index

    def test_agent_types_chunk_has_correct_heading(self):
        chunks = self._extract_and_chunk(self.REAL_CONTENT)
        agent_types_chunk = next(c for c in chunks if "Simple Reflex Agent" in c.text)
        assert agent_types_chunk.heading is not None
        assert "Four Basic Agent Types" in agent_types_chunk.heading

    def test_six_sections_produce_six_distinct_headings(self):
        chunks = self._extract_and_chunk(self.REAL_CONTENT)
        headings = {c.heading for c in chunks if c.heading}
        assert len(headings) == 6
