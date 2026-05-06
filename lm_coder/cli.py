"""CLI entry: chat with LM Studio local models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from lm_coder.client import LMStudioClient, LMStudioError
from lm_coder.config import Settings
from lm_coder.context_files import read_context_blocks
from lm_coder.parse_files import parse_generated_files
from lm_coder.safe_write import apply_file_plan


def _pick_default_model(client: LMStudioClient) -> str:
    models = client.list_models()
    if not models:
        raise LMStudioError("No models reported by LM Studio. Load a model in LM Studio.")
    first = models[0]
    mid = first.get("id") or first.get("name")
    if not mid:
        raise LMStudioError("Unexpected /models response shape.")
    return str(mid)


def cmd_models(client: LMStudioClient, console: Console) -> int:
    try:
        rows = client.list_models()
    except LMStudioError as e:
        console.print(f"[red]{e}[/red]")
        return 1
    if not rows:
        console.print("[yellow]No models listed.[/yellow]")
        return 0
    for m in rows:
        mid = m.get("id") or m.get("name", "?")
        console.print(f"  - [bold]{mid}[/bold]")
    return 0


def cmd_ask(
    client: LMStudioClient,
    console: Console,
    prompt: str,
    *,
    system: str,
    context_paths: list[str],
    temperature: float,
    max_tokens: int | None,
    stream: bool,
) -> int:
    user_parts: list[str] = []
    if context_paths:
        user_parts.append(read_context_blocks(context_paths))
    user_parts.append(prompt)
    user_content = "\n\n".join(user_parts)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        if stream:
            console.print("[dim]Assistant[/dim]:")
            for piece in client.chat_completion(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            ):
                console.print(piece, end="")
            console.print()
        else:
            data = client.chat_completion(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
            )
            assert isinstance(data, dict)
            text = _extract_message_text(data)
            console.print(Panel(Markdown(text), title="Assistant", border_style="green"))
    except LMStudioError as e:
        console.print(f"[red]{e}[/red]")
        return 1
    return 0


def _extract_message_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return str(data)
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    text: str
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        out: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(str(part.get("text", "")))
        text = "\n".join(out) if out else ""
    else:
        text = str(content or "")

    text = text.strip()
    if text:
        return text

    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return (
            "Note: visible answer was empty; showing internal reasoning only. "
            "Try a higher --max-tokens or disable thinking mode in LM Studio if this happens often.\n\n"
            + reasoning.strip()
        )
    return str(data)


def cmd_apply(
    console: Console,
    source_path: str,
    out_dir: str,
    *,
    dry_run: bool,
) -> int:
    src = Path(source_path).expanduser()
    if not src.is_file():
        console.print(f"[red]Not a file: {src}[/red]")
        return 1
    text = src.read_text(encoding="utf-8", errors="replace")
    files = parse_generated_files(text)
    if not files:
        console.print(
            "[yellow]No files extracted. Use `lm-coder build ... --out DIR` for new work, or add "
            "`FILE: path` lines before each ``` block in the saved text.[/yellow]"
        )
        return 1
    root = Path(out_dir).expanduser()
    touched, skipped = apply_file_plan(root, files, dry_run=dry_run)
    for p in touched:
        if dry_run:
            console.print(f"  [cyan]would write[/cyan] {p}")
        else:
            console.print(f"  [green]wrote[/green] {p}")
    for s in skipped:
        console.print(f"  [red]skip[/red] {s}")
    console.print(f"\n[bold]Done[/bold]: {len(touched)} path(s)" + (" (dry run)" if dry_run else ""))
    return 0


def cmd_build(
    client: LMStudioClient,
    console: Console,
    prompt: str,
    context_paths: list[str],
    out_dir: str,
    *,
    system: str,
    temperature: float,
    max_tokens: int | None,
    stream: bool,
    dry_run: bool,
    save_raw: str | None,
) -> int:
    user_parts: list[str] = []
    if context_paths:
        user_parts.append(read_context_blocks(context_paths))
    root = Path(out_dir).expanduser()
    user_parts.append(
        f"{prompt}\n\n"
        f"Project root on disk (all FILE: paths are relative to this directory):\n{root.resolve()}"
    )
    user_content = "\n\n".join(user_parts)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    text: str
    try:
        if stream:
            console.print("[dim]Generating…[/dim]")
            acc: list[str] = []
            for piece in client.chat_completion(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            ):
                console.print(piece, end="")
                acc.append(piece)
            console.print()
            text = "".join(acc)
        else:
            data = client.chat_completion(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
            )
            assert isinstance(data, dict)
            text = _extract_message_text(data)
            console.print("[dim]Model finished. Parsing files…[/dim]")
    except LMStudioError as e:
        console.print(f"[red]{e}[/red]")
        return 1

    if save_raw:
        raw_path = Path(save_raw).expanduser()
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(text, encoding="utf-8", errors="replace")
        console.print(f"[dim]Saved raw response to {raw_path.resolve()}[/dim]")

    files = parse_generated_files(text)
    if not files:
        console.print(
            "[yellow]No files extracted. Try a higher --max-tokens, or --save-raw to inspect output. "
            "Thinking models may need larger limits so FILE: blocks are not cut off.[/yellow]"
        )
        return 1

    touched, skipped = apply_file_plan(root, files, dry_run=dry_run)
    for p in touched:
        if dry_run:
            console.print(f"  [cyan]would write[/cyan] {p}")
        else:
            console.print(f"  [green]wrote[/green] {p}")
    for s in skipped:
        console.print(f"  [red]skip[/red] {s}")
    console.print(f"\n[bold]Done[/bold]: {len(touched)} path(s)" + (" (dry run)" if dry_run else ""))
    return 0


def cmd_chat(
    client: LMStudioClient,
    console: Console,
    *,
    system: str,
    temperature: float,
    max_tokens: int | None,
    stream: bool,
) -> int:
    history: list[dict[str, str]] = [{"role": "system", "content": system}]
    console.print(
        Panel.fit(
            "[bold]lm-coder[/bold] — type your message. Commands: "
            "[cyan]/exit[/cyan], [cyan]/clear[/cyan], [cyan]/model NAME[/cyan], "
            "[cyan]/raw[/cyan] multiline until [cyan]---[/cyan]. "
            "To create files on disk use: [cyan]lm-coder build \"…\" --out DIR[/cyan].",
            title="Chat",
        )
    )
    raw_mode = False
    while True:
        try:
            line = console.input("[bold green]You> [/bold green]").rstrip("\n")
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line.strip():
            continue
        if line.strip() == "/exit":
            break
        if line.strip() == "/clear":
            history = [{"role": "system", "content": system}]
            console.print("[dim]History cleared.[/dim]")
            continue
        if line.startswith("/model "):
            name = line[len("/model ") :].strip()
            if not name:
                console.print("[yellow]Usage: /model <id>[/yellow]")
                continue
            client.set_model(name)
            console.print(f"[dim]Model set to {name}[/dim]")
            continue
        if line.strip() == "/raw":
            raw_mode = not raw_mode
            console.print(f"[dim]raw_mode={raw_mode}[/dim]")
            continue
        if line.startswith("/include "):
            paths = line[len("/include ") :].strip().split()
            block = read_context_blocks(paths)
            history.append({"role": "user", "content": block})
            console.print(f"[dim]Included {len(paths)} path(s) as user message.[/dim]")
            continue

        user_text = line
        if raw_mode:
            console.print("[dim]End with a line containing only --- on its own.[/dim]")
            buf = [line]
            while True:
                try:
                    extra = input()
                except EOFError:
                    break
                if extra.strip() == "---":
                    break
                buf.append(extra)
            user_text = "\n".join(buf)

        history.append({"role": "user", "content": user_text})
        try:
            if stream:
                console.print("[bold magenta]Assistant>[/bold magenta] ", end="")
                acc: list[str] = []
                for piece in client.chat_completion(
                    history,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                ):
                    console.print(piece, end="")
                    acc.append(piece)
                console.print()
                assistant = "".join(acc)
            else:
                data = client.chat_completion(
                    history,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                )
                assert isinstance(data, dict)
                assistant = _extract_message_text(data)
                if "```" in assistant:
                    console.print(Markdown(assistant))
                else:
                    console.print(Panel(assistant, border_style="magenta"))
        except LMStudioError as e:
            console.print(f"[red]{e}[/red]")
            history.pop()
            continue

        history.append({"role": "assistant", "content": assistant})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lm-coder",
        description="Terminal coding assistant using LM Studio (local OpenAI-compatible API).",
    )
    p.add_argument(
        "--base-url",
        default=None,
        help="Override LM_STUDIO_BASE_URL (default http://127.0.0.1:1234/v1)",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Override LM_STUDIO_MODEL; if unset, uses first model from /v1/models",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP timeout seconds (default LM_STUDIO_TIMEOUT, 7200s; use 0 for no limit)",
    )
    def add_gen_flags(ap: argparse.ArgumentParser, *, stream_default: bool = True) -> None:
        ap.add_argument("--temperature", type=float, default=0.6)
        ap.add_argument("--max-tokens", type=int, default=None)
        ap.add_argument(
            "--stream",
            action=argparse.BooleanOptionalAction,
            default=stream_default,
            help="Stream tokens (default: on for ask/chat, off for build)",
        )

    sub = p.add_subparsers(dest="command", required=True)

    m = sub.add_parser("models", help="List models LM Studio exposes")
    m.set_defaults(handler="models")

    a = sub.add_parser("ask", help="Single-shot question")
    a.add_argument(
        "-c",
        "--context",
        action="append",
        default=[],
        metavar="FILE",
        help="Include a file (repeatable): -c src/main.py",
    )
    a.add_argument(
        "prompt",
        nargs="+",
        help="Question (quote if it contains flags)",
    )
    a.add_argument(
        "--system",
        default=None,
        help="System prompt (default: LM_CODER_SYSTEM_PROMPT or built-in)",
    )
    add_gen_flags(a)
    a.set_defaults(handler="ask")

    c = sub.add_parser("chat", help="Interactive multi-turn chat")
    c.add_argument(
        "--system",
        default=None,
        help="System prompt (default: LM_CODER_SYSTEM_PROMPT or built-in)",
    )
    add_gen_flags(c)
    c.set_defaults(handler="chat")

    b = sub.add_parser(
        "build",
        help="Generate files from a prompt and write them under --out (like a codegen agent)",
    )
    b.add_argument(
        "--out",
        "-o",
        required=True,
        metavar="DIR",
        help="Output directory (created if missing)",
    )
    b.add_argument(
        "-c",
        "--context",
        action="append",
        default=[],
        metavar="FILE",
        help="Include a file in the request (repeatable)",
    )
    b.add_argument(
        "--prompt-file",
        metavar="PATH",
        default=None,
        help="Read the build prompt from a UTF-8 file (best for long prompts on Windows/PowerShell)",
    )
    b.add_argument(
        "prompt",
        nargs="*",
        default=[],
        help="What to build (optional if --prompt-file is set)",
    )
    b.add_argument(
        "--system",
        default=None,
        help="Override LM_CODER_BUILD_SYSTEM",
    )
    b.add_argument(
        "--dry-run",
        action="store_true",
        help="List paths that would be written without writing",
    )
    b.add_argument(
        "--save-raw",
        default=None,
        metavar="PATH",
        help="Save the full model response to this file",
    )
    add_gen_flags(b, stream_default=False)
    b.set_defaults(handler="build")

    ap = sub.add_parser(
        "apply",
        help="Parse a saved model response and write files under --out",
    )
    ap.add_argument(
        "source",
        help="Text file containing FILE: lines and fenced file bodies",
    )
    ap.add_argument(
        "--out",
        "-o",
        required=True,
        metavar="DIR",
        help="Output directory",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Show paths only",
    )
    ap.set_defaults(handler="apply")

    return p


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console(highlight=False)

    handler_early = getattr(args, "handler", None)
    if handler_early == "apply":
        raise SystemExit(
            cmd_apply(
                console,
                args.source,
                args.out,
                dry_run=bool(args.dry_run),
            )
        )

    env = Settings.from_env()
    base = (args.base_url or env.base_url).rstrip("/")
    timeout = float(args.timeout) if args.timeout is not None else env.timeout_seconds

    client = LMStudioClient(base_url=base, model=args.model or env.model or "placeholder", timeout_seconds=timeout)

    model = args.model or env.model
    if not model:
        try:
            model = _pick_default_model(client)
        except LMStudioError as e:
            console.print(f"[red]{e}[/red]")
            raise SystemExit(1)
        client.set_model(model)

    console.print(f"[dim]Base URL:[/dim] {base}")
    console.print(f"[dim]Model:[/dim] {client.model}")

    handler = getattr(args, "handler", None)
    if handler == "models":
        raise SystemExit(cmd_models(client, console))

    system = getattr(args, "system", None) or env.system_prompt

    if handler == "ask":
        prompt_parts: list[str] = list(args.prompt)
        prompt = " ".join(prompt_parts).strip()
        if not prompt:
            console.print("[red]ask requires a prompt.[/red]")
            raise SystemExit(2)
        ctx = list(args.context or [])
        raise SystemExit(
            cmd_ask(
                client,
                console,
                prompt,
                system=system,
                context_paths=ctx,
                temperature=float(args.temperature),
                max_tokens=args.max_tokens,
                stream=bool(args.stream),
            )
        )

    if handler == "chat":
        raise SystemExit(
            cmd_chat(
                client,
                console,
                system=system,
                temperature=float(args.temperature),
                max_tokens=args.max_tokens,
                stream=bool(args.stream),
            )
        )

    if handler == "build":
        prompt = " ".join(args.prompt).strip()
        pf = getattr(args, "prompt_file", None)
        if pf:
            ppath = Path(pf).expanduser()
            if not ppath.is_file():
                console.print(f"[red]--prompt-file not found: {ppath}[/red]")
                raise SystemExit(2)
            file_prompt = ppath.read_text(encoding="utf-8", errors="replace").strip()
            if not file_prompt:
                console.print("[red]--prompt-file is empty.[/red]")
                raise SystemExit(2)
            prompt = f"{prompt}\n\n{file_prompt}".strip() if prompt else file_prompt
        if not prompt:
            console.print("[red]build requires a prompt on the command line or --prompt-file.[/red]")
            raise SystemExit(2)
        ctx = list(args.context or [])
        build_system = getattr(args, "system", None) or env.build_system_prompt
        mt = args.max_tokens if args.max_tokens is not None else env.build_default_max_tokens
        raise SystemExit(
            cmd_build(
                client,
                console,
                prompt,
                ctx,
                args.out,
                system=build_system,
                temperature=float(args.temperature),
                max_tokens=int(mt),
                stream=bool(args.stream),
                dry_run=bool(args.dry_run),
                save_raw=args.save_raw,
            )
        )

    console.print("[red]Unknown command[/red]")
    raise SystemExit(2)


if __name__ == "__main__":
    main()
