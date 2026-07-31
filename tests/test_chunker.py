"""
Tests for chunker.py: paragraph splitting, structure-aware header
detection, oversized-paragraph handling, and the min-word junk-chunk
filter (added after a real RTF file produced a 2-word "CHAPTER 2"
artifact chunk).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunker import chunk_text, split_into_paragraphs, split_by_headers, MIN_CHUNK_WORDS


class TestSplitIntoParagraphs:
    def test_blank_line_separates_paragraphs(self):
        text = "First paragraph.\n\nSecond paragraph."
        assert split_into_paragraphs(text) == ["First paragraph.", "Second paragraph."]

    def test_strips_whitespace_and_drops_empty(self):
        text = "  First.  \n\n\n\n   \n\nSecond.  "
        assert split_into_paragraphs(text) == ["First.", "Second."]

    def test_single_newline_does_not_split(self):
        text = "Line one.\nLine two."
        assert split_into_paragraphs(text) == ["Line one.\nLine two."]


class TestSplitByHeaders:
    def test_no_headers_returns_single_none_section(self):
        assert split_by_headers("Just plain text, no headers at all.") == [
            (None, "Just plain text, no headers at all.")
        ]

    def test_empty_text_returns_empty_list(self):
        assert split_by_headers("") == []
        assert split_by_headers("   ") == []

    def test_single_header_extracts_title_and_body(self):
        sections = split_by_headers("# Title\n\nBody content here.")
        assert sections == [("Title", "Body content here.")]

    def test_nested_headers_build_breadcrumb(self):
        text = "# Parent\n\n## Child\n\nContent under child."
        sections = split_by_headers(text)
        assert sections[-1][0] == "Parent > Child"

    def test_sibling_headers_do_not_leak_into_each_other(self):
        text = "# Doc\n\n## Section A\n\nContent A.\n\n## Section B\n\nContent B."
        sections = split_by_headers(text)
        headings = [h for h, _ in sections]
        assert "Doc > Section A" in headings
        assert "Doc > Section B" in headings

    def test_preamble_before_first_header_has_no_heading(self):
        text = "Some intro text.\n\n# First Header\n\nBody."
        sections = split_by_headers(text)
        assert sections[0] == (None, "Some intro text.")


class TestChunkText:
    def test_no_headers_single_chunk(self):
        chunks = chunk_text("A short paragraph with real content in it for testing purposes today.", "f.txt")
        assert len(chunks) == 1
        assert chunks[0].heading is None
        assert chunks[0].chunk_index == 0

    def test_gap_free_indices_across_multiple_chunks(self):
        long_para = "word " * 500  # forces the oversized-paragraph split path
        chunks = chunk_text(long_para, "f.txt", target_words=350, overlap_words=50)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(indices)))

    def test_oversized_paragraph_splits_with_overlap(self):
        long_para = "word " * 500
        chunks = chunk_text(long_para, "f.txt", target_words=350, overlap_words=50)
        assert len(chunks) >= 2
        assert len(chunks[0].text.split()) <= 350

    def test_headers_produce_correct_breadcrumbs_on_chunks(self):
        text = "# Compiler theory\n\nIntro paragraph with real content here for the test.\n\n## LR items\n\nMore real content about parsing here for this test."
        chunks = chunk_text(text, "f.md")
        headings = {c.heading for c in chunks}
        assert "Compiler theory" in headings
        assert "Compiler theory > LR items" in headings

    def test_headerless_file_matches_original_single_pass_behavior(self):
        text = "Paragraph one with real content.\n\nParagraph two with more real content."
        chunks = chunk_text(text, "plain.txt")
        assert all(c.heading is None for c in chunks)


class TestJunkChunkFilter:
    """Regression tests for the real bug: a bare 'CHAPTER 2' line, isolated
    by an immediately-following oversized paragraph, produced a 2-word
    chunk with zero retrieval value."""

    def test_isolated_short_line_before_oversized_paragraph_is_filtered(self):
        giant_paragraph = "11. Fundamental Definitions " + ("Agent perceives environment through sensors carefully. " * 60)
        text = f"CHAPTER 2\n\n{giant_paragraph}"
        chunks = chunk_text(text, "f.rtf")
        assert not any(c.text.strip() == "CHAPTER 2" for c in chunks)

    def test_filtered_indices_stay_contiguous(self):
        giant_paragraph = "word " * 500
        text = f"X\n\n{giant_paragraph}"
        chunks = chunk_text(text, "f.txt")
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(indices)))

    def test_genuinely_short_real_content_is_not_filtered(self):
        short_real = "Remember to buy new running shoes before the marathon next month."
        chunks = chunk_text(short_real, "short.txt")
        assert len(chunks) == 1

    def test_filter_counts_content_words_not_heading_prefix(self):
        """A near-empty section under a heading must still be filtered —
        the heading breadcrumb itself shouldn't pad the word count past
        MIN_CHUNK_WORDS."""
        text = "# Real Section\n\nThis section has plenty of real content in it for testing purposes here.\n\n## A Very Long Heading Path\n\nx"
        chunks = chunk_text(text, "f.md")
        assert not any(c.heading and c.heading.endswith("Heading Path") for c in chunks)
        assert any(c.heading == "Real Section" for c in chunks)

    def test_min_chunk_words_constant_is_reasonable(self):
        # sanity check the constant itself hasn't been accidentally set to
        # something that would filter real short notes
        assert 1 <= MIN_CHUNK_WORDS <= 15
