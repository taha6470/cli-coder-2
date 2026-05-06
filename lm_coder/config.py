"""Load settings from environment (LM Studio defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v.strip() if v and v.strip() else default


_DEFAULT_BUILD_SYSTEM = (
    "You write files to disk via the user's tooling. Output ONLY payloads in this exact "
    "format (repeat per file, no prose before the first FILE: line):\n\n"
    "FILE: relative/path/from/project/root.ext\n"
    "```\n"
    "...complete file contents...\n"
    "```\n\n"
    "Rules:\n"
    "- Use forward slashes in FILE: lines. No absolute paths, no '..'\n"
    "- Each file must be complete and valid; no truncated placeholders\n"
    "- Prefer multiple small files over one huge file when it helps structure\n"
    "- Text/UTF-8 only (no binary). After files, at most 3 lines of summary\n"
)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration."""

    base_url: str
    model: str
    timeout_seconds: float
    system_prompt: str
    build_system_prompt: str
    build_default_max_tokens: int

    @classmethod
    def from_env(cls) -> Settings:
        base = _env_str("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
        base = base.rstrip("/")
        model = _env_str("LM_STUDIO_MODEL", "")
        # Local LLMs (esp. large ctx / “thinking” models) often exceed 5 minutes.
        # Use LM_STUDIO_TIMEOUT=0 for no HTTP timeout (wait until LM Studio finishes).
        timeout = float(_env_str("LM_STUDIO_TIMEOUT", "7200"))
        system = _env_str(
            "LM_CODER_SYSTEM_PROMPT",
            (
                "You are an expert software engineer helping in a terminal IDE. "
                "Give concise, correct answers. Prefer real code over pseudocode. "
                "When changing files, show minimal complete snippets or full file "
                "content in fenced blocks with a path comment on the first line."
            ),
        )
        build_sys = _env_str("LM_CODER_BUILD_SYSTEM", _DEFAULT_BUILD_SYSTEM)
        build_tokens = int(_env_str("LM_CODER_BUILD_MAX_TOKENS", "16384"))
        return cls(
            base_url=base,
            model=model,
            timeout_seconds=timeout,
            system_prompt=system,
            build_system_prompt=build_sys,
            build_default_max_tokens=build_tokens,
        )
