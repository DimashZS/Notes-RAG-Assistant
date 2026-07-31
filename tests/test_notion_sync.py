"""
Tests for notion_sync.py: filename sanitization, Notion block-to-
markdown conversion, pagination, and the full sync lifecycle (create/
no-change/edit/delete/new) against a fake Notion client — no real API
calls.
"""

import sys
import os
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from notion_sync import (
    sanitize_filename,
    make_unique_filename,
    rich_text_to_plain,
    extract_page_title,
    block_to_lines,
    page_to_markdown,
    list_all_pages,
    sync,
)


def rt(text):
    return [{"type": "text", "text": {"content": text}, "plain_text": text, "annotations": {}}]


class TestSanitizeFilename:
    def test_keeps_safe_characters(self):
        assert sanitize_filename("Compiler Theory") == "Compiler Theory"

    def test_strips_unsafe_characters_and_collapses_whitespace(self):
        assert sanitize_filename("HSK 4: Prep & Notes!!") == "HSK 4 Prep Notes"

    def test_empty_or_whitespace_title_falls_back(self):
        assert sanitize_filename("  ") == "Untitled"
        assert sanitize_filename("") == "Untitled"

    def test_truncates_long_titles(self):
        assert len(sanitize_filename("x" * 200)) == 80


class TestMakeUniqueFilename:
    def test_collisions_get_numbered_suffixes(self):
        used = set()
        assert make_unique_filename("Notes", used) == "Notes.md"
        assert make_unique_filename("Notes", used) == "Notes-2.md"
        assert make_unique_filename("Notes", used) == "Notes-3.md"


class TestRichTextAndTitle:
    def test_rich_text_to_plain_joins_segments(self):
        assert rich_text_to_plain(rt("Hello ") + rt("world")) == "Hello world"
        assert rich_text_to_plain([]) == ""

    def test_extract_title_finds_title_property_by_type_not_key(self):
        standard = {"properties": {"title": {"type": "title", "title": rt("Compiler Theory")}}}
        assert extract_page_title(standard) == "Compiler Theory"

        custom_key = {"properties": {"Name": {"type": "title", "title": rt("Tennis Notes")},
                                       "Tags": {"type": "multi_select", "multi_select": []}}}
        assert extract_page_title(custom_key) == "Tennis Notes"

        no_title = {"properties": {}}
        assert extract_page_title(no_title) == "Untitled"


class TestBlockToLines:
    def test_paragraph_block(self):
        block = {"type": "paragraph", "paragraph": {"rich_text": rt("A paragraph.")}, "has_children": False}
        assert block_to_lines(None, block) == ["A paragraph."]

    def test_heading_blocks(self):
        h1 = {"type": "heading_1", "heading_1": {"rich_text": rt("Main")}, "has_children": False}
        assert block_to_lines(None, h1) == ["# Main"]
        h2 = {"type": "heading_2", "heading_2": {"rich_text": rt("Sub")}, "has_children": False}
        assert block_to_lines(None, h2) == ["## Sub"]

    def test_to_do_block_shows_checked_state(self):
        unchecked = {"type": "to_do", "to_do": {"rich_text": rt("Buy milk"), "checked": False}, "has_children": False}
        assert block_to_lines(None, unchecked) == ["- [ ] Buy milk"]
        checked = {"type": "to_do", "to_do": {"rich_text": rt("Done"), "checked": True}, "has_children": False}
        assert block_to_lines(None, checked) == ["- [x] Done"]

    def test_divider_produces_no_text(self):
        block = {"type": "divider", "divider": {}, "has_children": False}
        assert block_to_lines(None, block) == []

    def test_empty_text_block_produces_no_line(self):
        block = {"type": "paragraph", "paragraph": {"rich_text": []}, "has_children": False}
        assert block_to_lines(None, block) == []

    def test_child_page_never_gets_inlined(self):
        """Critical: a subpage is a SEPARATE note, discovered independently
        via list_all_pages() — inlining it here would duplicate content
        across two files."""
        block = {"type": "child_page", "child_page": {"title": "A Subpage"}, "has_children": True, "id": "sub-1"}
        assert block_to_lines(None, block) == []


class FakeBlocksChildren:
    def __init__(self, children_by_id, page_size=100):
        self.children_by_id = children_by_id
        self.page_size = page_size

    def list(self, **kwargs):
        block_id = kwargs["block_id"]
        all_children = self.children_by_id.get(block_id, [])
        cursor = kwargs.get("start_cursor")
        start = 0 if cursor is None else int(cursor)
        batch = all_children[start:start + self.page_size]
        next_start = start + self.page_size
        return {
            "results": batch,
            "has_more": next_start < len(all_children),
            "next_cursor": str(next_start) if next_start < len(all_children) else None,
        }


class FakeBlocks:
    def __init__(self, children_by_id, page_size=100):
        self.children = FakeBlocksChildren(children_by_id, page_size)


class FakeSearch:
    def __init__(self, pages, page_size=100):
        self.pages = pages
        self.page_size = page_size

    def __call__(self, **kwargs):
        cursor = kwargs.get("start_cursor")
        start = 0 if cursor is None else int(cursor)
        batch = self.pages[start:start + self.page_size]
        next_start = start + self.page_size
        return {
            "results": batch,
            "has_more": next_start < len(self.pages),
            "next_cursor": str(next_start) if next_start < len(self.pages) else None,
        }


class FakeClient:
    def __init__(self, pages=None, children_by_id=None, search_page_size=100):
        self.search = FakeSearch(pages or [], search_page_size)
        self.blocks = FakeBlocks(children_by_id or {})


def make_page(pid, title, edited):
    return {"id": pid, "properties": {"title": {"type": "title", "title": rt(title)}}, "last_edited_time": edited}


class TestPagination:
    def test_list_all_pages_walks_multiple_pages_of_results(self):
        pages = [make_page(f"id-{i}", f"Page {i}", "2026-01-01") for i in range(5)]
        client = FakeClient(pages=pages, search_page_size=2)  # force multiple fetches
        result = list_all_pages(client)
        assert len(result) == 5
        assert {p["title"] for p in result} == {f"Page {i}" for i in range(5)}


class TestPageToMarkdown:
    def test_nested_children_are_recursed_into(self):
        children_by_id = {
            "page-1": [
                {"id": "b1", "type": "heading_1", "heading_1": {"rich_text": rt("Topic")}, "has_children": False},
                {"id": "b2", "type": "bulleted_list_item", "bulleted_list_item": {"rich_text": rt("Top point")}, "has_children": True},
            ],
            "b2": [
                {"id": "b2a", "type": "bulleted_list_item", "bulleted_list_item": {"rich_text": rt("Nested point")}, "has_children": False},
            ],
        }
        client = FakeClient(children_by_id=children_by_id)
        markdown = page_to_markdown(client, "page-1", "Test Page")
        assert "# Test Page" in markdown
        assert "# Topic" in markdown
        assert "Top point" in markdown
        assert "Nested point" in markdown

    def test_child_page_content_not_duplicated_into_parent(self):
        children_by_id = {
            "parent": [
                {"id": "p1", "type": "paragraph", "paragraph": {"rich_text": rt("Parent content.")}, "has_children": False},
                {"id": "cp1", "type": "child_page", "child_page": {"title": "Subpage"}, "has_children": True},
            ],
        }
        client = FakeClient(children_by_id=children_by_id)
        markdown = page_to_markdown(client, "parent", "Parent")
        assert "Parent content." in markdown
        assert "Subpage" not in markdown


class TestSyncLifecycle:
    @pytest.fixture
    def tmp_sync_env(self, tmp_path):
        notes_dir = tmp_path / "notes"
        notes_dir.mkdir()
        state_path = tmp_path / "state.json"
        return str(notes_dir), str(state_path)

    def test_first_sync_creates_all_pages(self, tmp_sync_env):
        notes_dir, state_path = tmp_sync_env
        pages = [make_page("A", "Alpha", "t1"), make_page("B", "Beta", "t1")]
        children = {
            "A": [{"id": "a1", "type": "paragraph", "paragraph": {"rich_text": rt("Alpha content.")}, "has_children": False}],
            "B": [{"id": "b1", "type": "paragraph", "paragraph": {"rich_text": rt("Beta content.")}, "has_children": False}],
        }
        client = FakeClient(pages=pages, children_by_id=children)
        summary = sync(client, notes_dir=notes_dir, state_path=state_path)
        assert summary == {"created": 2, "updated": 0, "deleted": 0, "unchanged": 0}
        assert sorted(os.listdir(notes_dir)) == ["Alpha.md", "Beta.md"]

    def test_second_sync_no_changes_touches_nothing(self, tmp_sync_env):
        notes_dir, state_path = tmp_sync_env
        pages = [make_page("A", "Alpha", "t1")]
        children = {"A": [{"id": "a1", "type": "paragraph", "paragraph": {"rich_text": rt("Alpha content.")}, "has_children": False}]}
        client = FakeClient(pages=pages, children_by_id=children)

        sync(client, notes_dir=notes_dir, state_path=state_path)
        summary2 = sync(client, notes_dir=notes_dir, state_path=state_path)
        assert summary2 == {"created": 0, "updated": 0, "deleted": 0, "unchanged": 1}

    def test_edit_delete_and_new_all_handled_correctly(self, tmp_sync_env):
        notes_dir, state_path = tmp_sync_env
        pages1 = [make_page("A", "Alpha", "t1"), make_page("B", "Beta", "t1"), make_page("C", "Gamma", "t1")]
        children1 = {
            "A": [{"id": "a1", "type": "paragraph", "paragraph": {"rich_text": rt("Alpha content.")}, "has_children": False}],
            "B": [{"id": "b1", "type": "paragraph", "paragraph": {"rich_text": rt("Beta content.")}, "has_children": False}],
            "C": [{"id": "c1", "type": "paragraph", "paragraph": {"rich_text": rt("Gamma content.")}, "has_children": False}],
        }
        sync(FakeClient(pages=pages1, children_by_id=children1), notes_dir=notes_dir, state_path=state_path)

        # Second state: B edited, C gone (deleted/unshared), D new
        pages2 = [make_page("A", "Alpha", "t1"), make_page("B", "Beta", "t2"), make_page("D", "Delta", "t1")]
        children2 = {
            "A": children1["A"],
            "B": [{"id": "b1", "type": "paragraph", "paragraph": {"rich_text": rt("Beta EDITED.")}, "has_children": False}],
            "D": [{"id": "d1", "type": "paragraph", "paragraph": {"rich_text": rt("Delta content.")}, "has_children": False}],
        }
        summary = sync(FakeClient(pages=pages2, children_by_id=children2), notes_dir=notes_dir, state_path=state_path)

        assert summary == {"created": 1, "updated": 1, "deleted": 1, "unchanged": 1}
        assert sorted(os.listdir(notes_dir)) == ["Alpha.md", "Beta.md", "Delta.md"]
        with open(os.path.join(notes_dir, "Beta.md")) as f:
            assert "EDITED" in f.read()
        with open(os.path.join(notes_dir, "Alpha.md")) as f:
            assert "Alpha content." in f.read()
