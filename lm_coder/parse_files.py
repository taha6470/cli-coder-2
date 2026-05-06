"""Extract (relative_path, file_content) pairs from model markdown output."""

from __future__ import annotations

import re
from collections import OrderedDict

from lm_coder.safe_write import UnsafePathError, normalize_rel_path

# FILE: path/to/file
# ```optional
# content
# ```
FILE_THEN_FENCE = re.compile(
    r"(?:^|\n)\s*FILE:\s*([^\r\n]+)\s*\r?\n\s*```[^\n]*\r?\n(.*?)```",
    re.MULTILINE | re.DOTALL,
)

# ```lang path/to/file.ext
# content
# ```
FENCE_LANG_AND_PATH = re.compile(
    r"```\s*([a-zA-Z0-9_+#.\-]+)\s+([^\s`]+\.[a-zA-Z0-9]+)\s*\r?\n(.*?)```",
    re.DOTALL,
)

# ```path/to/file.ext   (first line is path with extension)
FENCE_PATH_ONLY = re.compile(
    r"```\s*([^\s`]+\.[a-zA-Z0-9]+)\s*\r?\n(.*?)```",
    re.DOTALL,
)

_LANG_ONLY = frozenset(
    {
        "text",
        "txt",
        "md",
        "markdown",
        "json",
        "yaml",
        "yml",
        "toml",
        "html",
        "htm",
        "xml",
        "css",
        "scss",
        "sass",
        "less",
        "js",
        "javascript",
        "mjs",
        "cjs",
        "ts",
        "tsx",
        "jsx",
        "typescript",
        "python",
        "py",
        "pyi",
        "sh",
        "bash",
        "shell",
        "zsh",
        "ps1",
        "powershell",
        "sql",
        "rust",
        "rs",
        "go",
        "c",
        "h",
        "cpp",
        "hpp",
        "cs",
        "java",
        "kt",
        "swift",
        "rb",
        "php",
        "vue",
        "svelte",
    }
)


def _finalize_body(body: str) -> str:
    b = body.replace("\r\n", "\n")
    if b and not b.endswith("\n"):
        b += "\n"
    return b


def _store(out: OrderedDict[str, str], path_raw: str, body: str) -> None:
    try:
        key = normalize_rel_path(path_raw)
    except UnsafePathError:
        return
    out[key] = _finalize_body(body)


def parse_generated_files(text: str) -> list[tuple[str, str]]:
    """
    Parse paths and file bodies from assistant output.
    Later matches override earlier ones for the same path.
    """
    ordered: OrderedDict[str, str] = OrderedDict()

    for m in FILE_THEN_FENCE.finditer(text):
        _store(ordered, m.group(1), m.group(2))

    for m in FENCE_LANG_AND_PATH.finditer(text):
        lang = m.group(1).lower()
        path_candidate = m.group(2)
        if lang in _LANG_ONLY:
            _store(ordered, path_candidate, m.group(3))

    for m in FENCE_PATH_ONLY.finditer(text):
        first = m.group(1)
        low = first.lower()
        base = low.rsplit(".", 1)[0] if "." in low else low
        if base in _LANG_ONLY and "." not in first:
            continue
        _store(ordered, first, m.group(2))

    if not ordered:
        m = re.search(r"```(?:html|htm)\s*\r?\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if m:
            ordered["index.html"] = _finalize_body(m.group(1))

    return list(ordered.items())
