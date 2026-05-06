"""HTTP client for LM Studio OpenAI-compatible API."""

from __future__ import annotations

import json
from typing import Any, Generator, Iterator

import httpx


def _httpx_timeout(timeout_seconds: float) -> httpx.Timeout | None:
    """httpx timeout; None means wait indefinitely (for long local generations)."""
    if timeout_seconds <= 0:
        return None
    return httpx.Timeout(timeout_seconds, connect=min(60.0, timeout_seconds))


class LMStudioError(RuntimeError):
    """API or transport failure."""


class LMStudioClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 300.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._model = model
        self._timeout = float(timeout_seconds)

    @property
    def model(self) -> str:
        return self._model

    def set_model(self, model: str) -> None:
        self._model = model

    def list_models(self) -> list[dict[str, Any]]:
        url = f"{self._base}/models"
        try:
            with httpx.Client(timeout=_httpx_timeout(self._timeout)) as client:
                r = client.get(url)
                r.raise_for_status()
        except httpx.HTTPError as e:
            raise LMStudioError(f"GET {url} failed: {e}") from e
        data = r.json()
        items = data.get("data") or []
        return list(items)

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.6,
        max_tokens: int | None = None,
        stream: bool = False,
    ) -> dict[str, Any] | Iterator[str]:
        url = f"{self._base}/chat/completions"
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if stream:
            return self._stream_chat(url, body)
        return self._blocking_chat(url, body)

    def _blocking_chat(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=_httpx_timeout(self._timeout)) as client:
                r = client.post(url, json=body)
                if r.status_code >= 400:
                    raise LMStudioError(self._format_error(r))
                return r.json()
        except httpx.HTTPError as e:
            raise LMStudioError(f"POST {url} failed: {e}") from e

    def _format_error(self, r: httpx.Response) -> str:
        try:
            detail = r.json()
        except json.JSONDecodeError:
            return f"{r.status_code} {r.text[:500]}"
        err = detail.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err
            return f"{r.status_code}: {msg}"
        return f"{r.status_code}: {detail}"

    def _stream_chat(self, url: str, body: dict[str, Any]) -> Iterator[str]:
        try:
            with httpx.Client(timeout=_httpx_timeout(self._timeout)) as client:
                with client.stream("POST", url, json=body) as r:
                    if r.status_code >= 400:
                        text = r.read().decode("utf-8", errors="replace")
                        raise LMStudioError(f"{r.status_code}: {text[:800]}")
                    for line in r.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            yield piece
        except httpx.HTTPError as e:
            raise LMStudioError(f"stream POST {url} failed: {e}") from e
