"""Resolve paths safely under an output root (no path traversal)."""

from __future__ import annotations

from pathlib import Path, PurePosixPath


class UnsafePathError(ValueError):
    """Relative path escapes --out directory."""


def normalize_rel_path(raw: str) -> str:
    s = raw.strip().strip("`").strip('"').strip("'")
    s = s.replace("\\", "/").lstrip("/")
    if s.startswith("./"):
        s = s[2:]
    parts: list[str] = []
    for p in PurePosixPath(s).parts:
        if p in (".", ""):
            continue
        if p == "..":
            raise UnsafePathError(f"Invalid path segment in {raw!r}")
        parts.append(p)
    if not parts:
        raise UnsafePathError(f"Empty path after normalize: {raw!r}")
    return "/".join(parts)


def resolve_under_root(root: Path, rel: str) -> Path:
    root = root.expanduser().resolve()
    rel_norm = normalize_rel_path(rel)
    candidate = (root / rel_norm).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as e:
        raise UnsafePathError(f"Path escapes output directory: {rel!r}") from e
    return candidate


def write_text_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def apply_file_plan(
    root: Path,
    files: list[tuple[str, str]],
    *,
    dry_run: bool,
) -> tuple[list[str], list[str]]:
    """Write or dry-run files under root. Returns (paths_touched, skip_messages)."""
    touched: list[str] = []
    skipped: list[str] = []
    for rel, body in files:
        try:
            path = resolve_under_root(root, rel)
        except UnsafePathError as e:
            skipped.append(f"{rel}: {e}")
            continue
        if dry_run:
            touched.append(str(path))
        else:
            write_text_file(path, body)
            touched.append(str(path))
    return touched, skipped
