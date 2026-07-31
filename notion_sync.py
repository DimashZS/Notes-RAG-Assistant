"""
Pulls pages directly from Notion via the official API and writes them
as .md files into notes/ — replacing the manual "export workspace,
unzip, drag into notes/" step from earlier in this project.

    export NOTION_API_KEY=secret_...  (or ntn_... for newer integrations)
    python notion_sync.py

After this runs, notes/ reflects your live Notion content. Run
`python build_index.py` afterward as normal — incremental indexing
(index_manifest.py) automatically figures out which files actually
changed, so this script's only job is "make notes/ match Notion,"
nothing about embeddings or the index itself. Clean separation: this
script doesn't know embeddings exist, build_index.py doesn't know
Notion exists.

ONE-TIME SETUP (do this before running):
  1. Go to notion.so/my-integrations, create a new internal integration,
     copy its "Internal Integration Secret."
  2. In Notion, open each page (or workspace top-level page) you want
     synced, click "..." -> "Connections" -> add your integration.
     Only pages explicitly shared this way are visible to the API.
  3. export NOTION_API_KEY=<that secret>

Output is written as Markdown with real '#'/'##' headers derived from
Notion's heading blocks, so the existing structure-aware chunker
(chunker.py) works on synced notes exactly the same way it works on
manually-exported ones — no special-casing needed downstream.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from notion_client import Client

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NOTES_DIR = os.path.join(_BASE_DIR, "notes")
STATE_PATH = os.path.join(_BASE_DIR, "notion_sync_state.json")

# Block types that hold rich_text directly under their own key, and the
# markdown prefix each one gets. Anything not listed here (dividers,
# images, etc.) is either handled specially below or skipped.
_TEXT_BLOCK_PREFIXES = {
    "paragraph": "",
    "heading_1": "# ",
    "heading_2": "## ",
    "heading_3": "### ",
    "bulleted_list_item": "- ",
    "numbered_list_item": "1. ",
    "quote": "> ",
}


def sanitize_filename(title: str, max_length: int = 80) -> str:
    """Turn a Notion page title into a safe filesystem filename."""
    title = title.strip() or "Untitled"
    # Replace anything that isn't alphanumeric, space, hyphen, or underscore
    safe = re.sub(r'[^\w\s\-]', '', title, flags=re.UNICODE)
    safe = re.sub(r'\s+', ' ', safe).strip()
    if not safe:
        safe = "Untitled"
    return safe[:max_length]


def make_unique_filename(title: str, used: set[str]) -> str:
    """Sanitize a title into a .md filename, appending -2, -3... on collision
    within THIS sync run (two Notion pages can share a title)."""
    base = sanitize_filename(title)
    candidate = f"{base}.md"
    n = 2
    while candidate in used:
        candidate = f"{base}-{n}.md"
        n += 1
    used.add(candidate)
    return candidate


def rich_text_to_plain(rich_text: list[dict]) -> str:
    """Join a Notion rich_text array's plain_text — this discards
    formatting (bold/italic/links) since the RAG pipeline only needs
    the actual words, not presentation."""
    return "".join(segment.get("plain_text", "") for segment in rich_text)


def extract_page_title(page: dict) -> str:
    """Find the title property in a Notion page object — its key isn't
    always literally 'title' (database-row pages can name it anything),
    so search by property TYPE instead of by key name."""
    for prop in page.get("properties", {}).values():
        if prop.get("type") == "title":
            return rich_text_to_plain(prop.get("title", [])) or "Untitled"
    return "Untitled"


def list_all_pages(client: Client) -> list[dict]:
    """Return every page the integration has been shared with, as
    {'id', 'title', 'last_edited_time'} dicts. Paginated per Notion's API."""
    pages = []
    cursor = None
    while True:
        kwargs = {"filter": {"property": "object", "value": "page"}, "page_size": 100}
        if cursor:
            kwargs["start_cursor"] = cursor
        response = client.search(**kwargs)
        for page in response.get("results", []):
            pages.append({
                "id": page["id"],
                "title": extract_page_title(page),
                "last_edited_time": page.get("last_edited_time", ""),
            })
        if not response.get("has_more"):
            break
        cursor = response.get("next_cursor")
    return pages


def fetch_block_children(client: Client, block_id: str) -> list[dict]:
    """Fetch all children of a block/page, paginated."""
    children = []
    cursor = None
    while True:
        kwargs = {"block_id": block_id, "page_size": 100}
        if cursor:
            kwargs["start_cursor"] = cursor
        response = client.blocks.children.list(**kwargs)
        children.extend(response.get("results", []))
        if not response.get("has_more"):
            break
        cursor = response.get("next_cursor")
    return children


def block_to_lines(client: Client, block: dict, depth: int = 0) -> list[str]:
    """
    Convert one Notion block (and, recursively, its children) into
    plain-text/markdown lines. child_page/child_database blocks are
    deliberately NOT inlined here — they're separate pages, discovered
    independently via list_all_pages(), so inlining them would
    duplicate content across two files.
    """
    block_type = block.get("type")
    lines: list[str] = []
    indent = "  " * depth

    if block_type in _TEXT_BLOCK_PREFIXES:
        text = rich_text_to_plain(block[block_type].get("rich_text", []))
        if text.strip():
            lines.append(f"{indent}{_TEXT_BLOCK_PREFIXES[block_type]}{text}")

    elif block_type == "to_do":
        text = rich_text_to_plain(block["to_do"].get("rich_text", []))
        checked = "x" if block["to_do"].get("checked") else " "
        if text.strip():
            lines.append(f"{indent}- [{checked}] {text}")

    elif block_type == "toggle":
        text = rich_text_to_plain(block["toggle"].get("rich_text", []))
        if text.strip():
            lines.append(f"{indent}{text}")
        # toggle content is just its children, handled by the recursion below

    elif block_type == "code":
        text = rich_text_to_plain(block["code"].get("rich_text", []))
        if text.strip():
            lines.append(f"{indent}```\n{text}\n```")

    elif block_type == "callout":
        text = rich_text_to_plain(block["callout"].get("rich_text", []))
        if text.strip():
            lines.append(f"{indent}> {text}")

    elif block_type == "divider":
        pass  # no text content — skip, don't need a horizontal rule in extracted text

    elif block_type in ("child_page", "child_database"):
        return lines  # separate page, don't recurse or inline — see docstring

    # else: unhandled block type (image, embed, table, etc.) — skip silently.
    # These carry no useful plain text for a personal-notes RAG pipeline.

    if block.get("has_children") and block_type not in ("child_page", "child_database"):
        for child in fetch_block_children(client, block["id"]):
            lines.extend(block_to_lines(client, child, depth=depth + (1 if block_type == "toggle" else 0)))

    return lines


def page_to_markdown(client: Client, page_id: str, title: str) -> str:
    """Fetch a page's full content and render it as Markdown text."""
    lines = [f"# {title}", ""]
    for block in fetch_block_children(client, page_id):
        lines.extend(block_to_lines(client, block))
    return "\n\n".join(lines)


def load_state(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}


def save_state(path: str, state: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)


def sync(client: Client, notes_dir: str = NOTES_DIR, state_path: str = STATE_PATH) -> dict:
    """
    Sync notes_dir to match the current state of Notion. Returns a
    summary dict {created, updated, deleted, unchanged} for reporting.
    """
    os.makedirs(notes_dir, exist_ok=True)
    old_state = load_state(state_path)

    logger.info("Listing pages shared with this integration...")
    current_pages = list_all_pages(client)
    logger.info("Found %d page(s).", len(current_pages))

    new_state: dict = {}
    used_filenames = {info["filename"] for info in old_state.values()}
    created = updated = unchanged = 0

    for page in current_pages:
        pid, title, edited = page["id"], page["title"], page["last_edited_time"]
        prior = old_state.get(pid)

        if prior and prior["last_edited_time"] == edited:
            new_state[pid] = prior
            unchanged += 1
            continue

        filename = prior["filename"] if prior else make_unique_filename(title, used_filenames)
        logger.info("  %s '%s' -> %s", "Updating" if prior else "Creating", title, filename)
        content = page_to_markdown(client, pid, title)
        with open(os.path.join(notes_dir, filename), "w", encoding="utf-8") as fh:
            fh.write(content)
        new_state[pid] = {"filename": filename, "title": title, "last_edited_time": edited}
        (updated if prior else created)  # (no-op, just documenting intent below)
        if prior:
            updated += 1
        else:
            created += 1

    current_ids = {p["id"] for p in current_pages}
    deleted = 0
    for pid, info in old_state.items():
        if pid not in current_ids:
            stale_path = os.path.join(notes_dir, info["filename"])
            if os.path.isfile(stale_path):
                os.remove(stale_path)
                logger.info("  Removing '%s' (no longer shared with integration)", info["filename"])
            deleted += 1

    save_state(state_path, new_state)
    return {"created": created, "updated": updated, "deleted": deleted, "unchanged": unchanged}


def main() -> None:
    api_key = os.environ.get("NOTION_API_KEY")
    if not api_key:
        print("Set NOTION_API_KEY first: export NOTION_API_KEY=secret_... "
              "(get one at notion.so/my-integrations, then share your pages with it)")
        return

    client = Client(auth=api_key)
    summary = sync(client)

    print(f"\nSync complete: {summary['created']} new, {summary['updated']} updated, "
          f"{summary['deleted']} deleted, {summary['unchanged']} unchanged.")
    print("Next: run 'python build_index.py' to update the search index.")


if __name__ == "__main__":
    main()
