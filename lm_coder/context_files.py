"""Attach local file contents to the prompt."""

from __future__ import annotations

from pathlib import Path


def read_context_blocks(paths: list[str], max_chars_per_file: int = 80_000) -> str:
    """Build a single user-visible context string from files."""
    parts: list[str] = []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            parts.append(f"### Missing file: {raw}\n")
            continue
        if p.is_dir():
            parts.append(f"### Skipped directory (not a file): {p}\n")
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            parts.append(f"### Could not read {p}: {e}\n")
            continue
        if len(text) > max_chars_per_file:
            text = text[:max_chars_per_file] + "\n\n[truncated]\n"
        rel = str(p)
        parts.append(f"### File: {rel}\n```\n{text}\n```\n")
    return "\n".join(parts).strip()
