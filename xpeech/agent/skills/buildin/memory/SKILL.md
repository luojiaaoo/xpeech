---
name: memory
description: Two-layer memory system with grep-based recall.
always: true
internal: true
---

# Memory

## Structure

- `memory/MEMORY.md` — Long-term facts (preferences, project context, relationships). Always loaded into your context.
- `memory/HISTORY.md` — Append-only event log. The system prompt includes its last four lines after long-term memory. Each entry starts with [YYYY-MM-DD HH:MM]. Search the file for older entries. For detailed conversations or background runs, find the session with `list_sessions` and read its saved messages with `read_session`.

## Search Past Events

Choose the search method based on file size:

- Small `memory/HISTORY.md`: use `read_file`, then search in-memory
- Large or long-lived `memory/HISTORY.md`: use the `shell` tool for targeted search

Examples:
- `grep -i "keyword" memory/HISTORY.md`

Prefer targeted command-line search for large history files.

## When to Update MEMORY.md

Write important facts immediately using `edit_file` or `write_file`:
- User preferences ("I prefer dark mode")
- Project context ("The API uses OAuth2")
- Relationships ("Alice is the project lead")

## Auto-consolidation

Old conversations are automatically summarized and appended to HISTORY.md when the session grows large. Long-term facts are extracted to MEMORY.md. You don't need to manage this.
