#!/usr/bin/env python3
"""Shared core for the Zed ACP agents in this folder (bedrock_acp.py, azure_acp.py).

Keep this file in the same directory as the provider scripts; they import it.

The core holds everything that is not provider-specific: the ACP JSON-RPC
plumbing, the agent loop (tool rounds, cancellation, history repair, context
trimming), the workspace tools and session storage. Provider scripts only
translate the history into their API format, stream the reply back, and add
their own slash commands.

Optional environment variables:
  ACP_MAX_TOOL_HOPS        tool rounds per user message before pausing (default 100)
  ACP_COMMAND_TIMEOUT      default run_command timeout in seconds (default 600)
  ACP_MAX_TOOL_OUTPUT      max characters of one tool result sent to the model (default 20000)
  ACP_READ_FILE_LIMIT      max characters returned by one read_file call (default 60000)
  ACP_CONTEXT_CHAR_BUDGET  history size in characters before old tool outputs are
                           trimmed (default 400000, roughly 100k tokens)
  ACP_INSTRUCTION_FILES    comma-separated workspace files added to the system prompt
                           (default "AGENTS.md,INSTRUCTIONS.md", case-insensitive)
"""

from __future__ import annotations

import fnmatch
import json
import os
import platform
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse


# --------------------------------------------------------------------------- config


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


MAX_TOOL_HOPS = env_int("ACP_MAX_TOOL_HOPS", 100)
COMMAND_TIMEOUT = env_int("ACP_COMMAND_TIMEOUT", 600)
COMMAND_TIMEOUT_MAX = 3600
MAX_TOOL_OUTPUT = env_int("ACP_MAX_TOOL_OUTPUT", 20_000)
READ_FILE_LIMIT = env_int("ACP_READ_FILE_LIMIT", 60_000)
CONTEXT_CHAR_BUDGET = env_int("ACP_CONTEXT_CHAR_BUDGET", 400_000)
KEEP_RECENT_MESSAGES = 10
INSTRUCTION_FILES = [
    n.strip()
    for n in (os.environ.get("ACP_INSTRUCTION_FILES") or "AGENTS.md,INSTRUCTIONS.md").split(",")
    if n.strip()
]
MAX_INSTRUCTION_CHARS = 100_000
MAX_DIFF_CHARS = 300_000
UI_OUTPUT_LIMIT = 12_000

IGNORED_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__",
    ".mypy_cache", ".pytest_cache", "dist", "build", ".next", "target",
}
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")

# Zed started from the Dock/Finder often lacks these on PATH (az, cargo, uv, ...).
# They are appended, so anything already on PATH keeps priority.
_EXTRA_PATHS = ["/opt/homebrew/bin", "/usr/local/bin", str(Path.home() / ".cargo" / "bin"), str(Path.home() / ".local" / "bin")]


def _extend_path() -> None:
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    for extra in _EXTRA_PATHS:
        if extra not in parts and Path(extra).is_dir():
            parts.append(extra)
    os.environ["PATH"] = os.pathsep.join(parts)


_extend_path()


# --------------------------------------------------------------------------- protocol I/O

_OUT_LOCK = threading.Lock()


def send(msg: dict) -> None:
    data = json.dumps(msg)
    with _OUT_LOCK:
        sys.stdout.write(data + "\n")
        sys.stdout.flush()


def reply(req_id, result: dict) -> None:
    send({"jsonrpc": "2.0", "id": req_id, "result": result})


def reply_error(req_id, code: int, message: str) -> None:
    send({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


def notify_update(sid: str, update: dict) -> None:
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": update}})


def notify_chunk(sid: str, text: str) -> None:
    if text:
        notify_update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}})


def log(text: str) -> None:
    sys.stderr.write(f"[acp] {text}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------- shared types


class Cancelled(Exception):
    """Raised inside a provider stream when the user pressed stop."""


class ProviderError(Exception):
    """A provider call failed. kind='context' means the prompt was too long."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict | None
    error: str | None = None


@dataclass
class TurnResult:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop: str = "end_turn"  # end_turn | tool_use | max_tokens | refusal
    usage: dict = field(default_factory=dict)


@dataclass
class ToolOutcome:
    output: str
    is_error: bool = False
    diff: tuple[str, str | None, str] | None = None  # (abs_path, old_text, new_text)


class TurnIO:
    """What a provider uses to stream into Zed and to notice cancellation."""

    def __init__(self, sid: str, cancel: threading.Event):
        self.sid = sid
        self.cancel = cancel
        self.emitted = False

    def text(self, s: str) -> None:
        if s:
            self.emitted = True
            notify_chunk(self.sid, s)

    def thought(self, s: str) -> None:
        if s:
            self.emitted = True
            notify_update(self.sid, {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": s}})

    def note(self, s: str) -> None:
        notify_chunk(self.sid, s)

    @property
    def cancelled(self) -> bool:
        return self.cancel.is_set()

    def check(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()


def parse_tool_args(raw: str | None) -> tuple[dict | None, str | None]:
    raw = (raw or "").strip()
    if not raw:
        return {}, None
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"tool arguments were not valid JSON ({exc.msg} at char {exc.pos}); nothing was executed"
    if not isinstance(val, dict):
        return None, "tool arguments must be a JSON object; nothing was executed"
    return val, None


def tool_result_text(m: dict) -> str:
    """Tool output as sent to a model that has no separate error flag."""
    out = m.get("output") or "(no output)"
    if m.get("is_error") and not out.startswith(("Error", "exit_code")):
        out = f"Error: {out}"
    return out


# --------------------------------------------------------------------------- tool specs

TOOL_SPECS: list[dict] = [
    {
        "name": "list_files",
        "description": "List non-ignored files under a workspace directory (respects .gitignore).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory relative to the workspace root (default '.')"},
                "max_depth": {"type": "integer", "description": "Maximum directory depth (default 3)"},
            },
        },
    },
    {
        "name": "search_files",
        "description": "Search for text or a regex across non-ignored workspace files. Returns file:line: match.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text or regex pattern (case-insensitive)"},
                "path": {"type": "string", "description": "Subdirectory to search (default '.')"},
                "glob": {"type": "string", "description": "Optional filename glob, e.g. '*.py' or '*.rs'"},
                "is_regex": {"type": "boolean", "description": "Treat query as a regex (default false)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file. Large files are cut off; use start_line/end_line to page through them.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root"},
                "start_line": {"type": "integer", "description": "First line to return, 1-based (optional)"},
                "end_line": {"type": "integer", "description": "Last line to return, inclusive (optional)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "edit_file",
        "description": (
            "Replace an exact text snippet in an existing file. Read the file first and copy old_text exactly, "
            "with enough surrounding lines to be unique. Prefer this over write_file for existing files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root"},
                "old_text": {"type": "string", "description": "Exact text to replace"},
                "new_text": {"type": "string", "description": "Replacement text"},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a UTF-8 text file (parent directories are created).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root"},
                "content": {"type": "string", "description": "Full file contents"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_command",
        "description": (
            "Run a shell command in the workspace and return exit code plus combined stdout/stderr. "
            "No interactive input is available. Long output is shortened in the middle."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run"},
                "workdir": {"type": "string", "description": "Subdirectory to run in (default: workspace root)"},
                "timeout_seconds": {
                    "type": "integer",
                    "description": f"Timeout in seconds (default {COMMAND_TIMEOUT}, max {COMMAND_TIMEOUT_MAX})",
                },
            },
            "required": ["command"],
        },
    },
]
TOOLS_BY_NAME = {t["name"]: t for t in TOOL_SPECS}


# --------------------------------------------------------------------------- workspace helpers


def workspace_root(cwd: str) -> Path:
    return Path(cwd or os.getcwd()).resolve()


def resolve_path(cwd: str, raw_path: str) -> Path:
    if raw_path.startswith("file://"):
        raw_path = unquote(urlparse(raw_path).path)
    base = workspace_root(cwd)
    target = (base / raw_path).resolve()
    if target != base and not target.is_relative_to(base):
        raise ValueError(f"path escapes the workspace: {raw_path}")
    return target


def load_gitignore_patterns(base: Path) -> list[str]:
    gi = base / ".gitignore"
    if not gi.is_file():
        return []
    return [
        line.rstrip("/")
        for raw in gi.read_text(encoding="utf-8", errors="ignore").splitlines()
        if (line := raw.strip()) and not line.startswith(("#", "!"))
    ]


def is_ignored_path(rel_posix: str, name: str, patterns: list[str]) -> bool:
    if name in IGNORED_DIRS:
        return True
    for pat in patterns:
        clean = pat.lstrip("/")
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, clean) or fnmatch.fnmatch(rel_posix, f"*/{clean}"):
                return True
        elif fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
            return True
    return False


def iter_workspace_files(base: Path, root: Path, max_depth: int | None = None) -> list[Path]:
    """Non-ignored files under root via git ls-files, falling back to .gitignore + IGNORED_DIRS."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=10,
        )
        if proc.returncode == 0:
            files = []
            for entry in proc.stdout.decode("utf-8", errors="ignore").split("\0"):
                if not entry or (max_depth is not None and len(Path(entry).parent.parts) > max_depth):
                    continue
                p = root / entry
                if p.is_file():
                    files.append(p)
            return sorted(files)
    except (OSError, subprocess.SubprocessError):
        pass
    patterns, files = load_gitignore_patterns(base), []
    for cur, dirs, filenames in os.walk(root):
        cur_path = Path(cur)
        depth = len(cur_path.relative_to(root).parts)
        dirs[:] = [d for d in sorted(dirs) if not is_ignored_path((cur_path / d).relative_to(base).as_posix(), d, patterns)]
        if max_depth is not None and depth >= max_depth:
            dirs.clear()
        for f in sorted(filenames):
            fp = cur_path / f
            if not is_ignored_path(fp.relative_to(base).as_posix(), f, patterns):
                files.append(fp)
    return files


def clip(text: str, limit: int) -> str:
    """Keep the start and the end (where errors and summaries usually are)."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n\n... [{len(text) - limit:,} characters omitted] ...\n\n{text[-tail:]}"


def _read_clipped(fh, limit: int) -> str:
    size = fh.seek(0, os.SEEK_END)
    if size <= limit * 2:
        fh.seek(0)
        return clip(fh.read().decode("utf-8", errors="replace"), limit)
    head_n, tail_n = limit * 2 // 3, limit // 3
    fh.seek(0)
    head = fh.read(head_n).decode("utf-8", errors="replace")
    fh.seek(size - tail_n)
    tail = fh.read(tail_n).decode("utf-8", errors="replace")
    return f"{head}\n\n... [{size - head_n - tail_n:,} bytes omitted] ...\n\n{tail}"


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=3)
                return
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
        proc.wait(timeout=5)
    except (ProcessLookupError, PermissionError, OSError, subprocess.TimeoutExpired):
        pass


def run_shell(command: str, cwd: Path, timeout: int, cancel: threading.Event | None) -> ToolOutcome:
    env = dict(
        os.environ,
        NO_COLOR="1", CARGO_TERM_COLOR="never", TERM="dumb",
        PAGER="cat", GIT_PAGER="cat", GIT_TERMINAL_PROMPT="0",
    )
    extra = {"start_new_session": True} if os.name == "posix" else {}
    status = None
    with tempfile.TemporaryFile() as out:
        # stdin=DEVNULL: the ACP protocol itself runs over our stdin, a child must never read it.
        proc = subprocess.Popen(
            command, shell=True, cwd=str(cwd), stdin=subprocess.DEVNULL,
            stdout=out, stderr=subprocess.STDOUT, env=env, **extra,
        )
        deadline = time.monotonic() + timeout
        while True:
            try:
                proc.wait(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if cancel is not None and cancel.is_set():
                    status = "cancelled by user"
                elif time.monotonic() >= deadline:
                    status = f"timed out after {timeout}s and was killed"
                else:
                    continue
                _kill_tree(proc)
                break
        text = ANSI_RE.sub("", _read_clipped(out, MAX_TOOL_OUTPUT)).strip()
    header = f"exit_code={proc.returncode}" + (f" ({status})" if status else "")
    return ToolOutcome(f"{header}\n{text}" if text else header, status is not None or proc.returncode != 0)


# --------------------------------------------------------------------------- tool execution


def execute_tool(cwd: str, name: str, args: dict, cancel: threading.Event | None = None) -> ToolOutcome:
    spec = TOOLS_BY_NAME.get(name)
    if spec is None:
        return ToolOutcome(f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOLS_BY_NAME)}", True)
    missing = [k for k in spec["parameters"].get("required", []) if k not in args]
    if missing:
        return ToolOutcome(f"Error: missing required argument(s): {', '.join(missing)}", True)
    try:
        base = workspace_root(cwd)

        if name == "list_files":
            root = resolve_path(cwd, args.get("path") or ".")
            if not root.is_dir():
                return ToolOutcome(f"Error: not a directory: {args.get('path') or '.'}", True)
            entries = []
            for fp in iter_workspace_files(base, root, max_depth=int(args.get("max_depth") or 3)):
                entries.append(fp.relative_to(base).as_posix())
                if len(entries) >= 300:
                    entries.append("... (truncated at 300 files; narrow the path or lower max_depth)")
                    break
            return ToolOutcome("\n".join(entries) or "(empty directory)")

        if name == "search_files":
            root = resolve_path(cwd, args.get("path") or ".")
            query, file_glob = str(args["query"]), args.get("glob") or ""
            try:
                pattern = re.compile(query, re.IGNORECASE) if args.get("is_regex") else None
            except re.error as exc:
                return ToolOutcome(f"Error: invalid regex: {exc}", True)
            needle, matches = query.lower(), []
            for fp in iter_workspace_files(base, root):
                if file_glob and not fnmatch.fnmatch(fp.name, file_glob):
                    continue
                try:
                    if fp.stat().st_size > 512_000:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rel = fp.relative_to(base).as_posix()
                for idx, line in enumerate(text.splitlines(), 1):
                    if pattern.search(line) if pattern else (needle in line.lower()):
                        matches.append(f"{rel}:{idx}: {line.strip()[:200]}")
                        if len(matches) >= 100:
                            matches.append("... (truncated at 100 matches; narrow the query, path or glob)")
                            return ToolOutcome("\n".join(matches))
            return ToolOutcome("\n".join(matches) or f"No matches for '{query}'.")

        if name == "read_file":
            p = resolve_path(cwd, args["path"])
            if p.is_dir():
                return ToolOutcome(f"Error: {args['path']} is a directory; use list_files.", True)
            if not p.is_file():
                return ToolOutcome(f"Error: file not found: {args['path']}", True)
            raw = p.read_bytes()
            if b"\0" in raw[:8000]:
                return ToolOutcome(f"Error: {args['path']} looks like a binary file ({len(raw):,} bytes).", True)
            lines = raw.decode("utf-8", errors="replace").splitlines(keepends=True)
            total = len(lines)
            start = max(1, int(args.get("start_line") or 1))
            end = min(total, int(args.get("end_line") or total))
            if total and start > total:
                return ToolOutcome(f"Error: start_line {start} is past the end of the file ({total} lines).", True)
            chunk, size, last = [], 0, start - 1
            for i in range(start - 1, end):
                if chunk and size + len(lines[i]) > READ_FILE_LIMIT:
                    break
                chunk.append(lines[i])
                size += len(lines[i])
                last = i + 1
            out = clip("".join(chunk), READ_FILE_LIMIT)
            if start > 1 or last < total:
                out += f"\n[read_file: showing lines {start}-{last} of {total}; use start_line/end_line for more]"
            return ToolOutcome(out or "(empty file)")

        if name == "edit_file":
            p = resolve_path(cwd, args["path"])
            if not p.is_file():
                return ToolOutcome(f"Error: file not found: {args['path']} (use write_file to create it)", True)
            original = p.read_bytes().decode("utf-8", errors="replace")  # keep \r\n intact
            old_text, new_text = str(args["old_text"]), str(args["new_text"])
            if not old_text:
                return ToolOutcome("Error: old_text must not be empty.", True)
            crlf = "\r\n" in original
            work = original.replace("\r\n", "\n") if crlf else original
            if crlf:
                old_text, new_text = old_text.replace("\r\n", "\n"), new_text.replace("\r\n", "\n")
            count = work.count(old_text)
            if count == 0:
                hint = ""
                if old_text.strip() and old_text.strip() in work:
                    hint = " A match exists when ignoring leading/trailing whitespace; re-read the file and copy the exact indentation."
                return ToolOutcome(f"Error: old_text not found in {args['path']}.{hint} Read the file first.", True)
            replace_all = bool(args.get("replace_all", False))
            if count > 1 and not replace_all:
                return ToolOutcome(
                    f"Error: old_text matched {count} times in {args['path']}. Include more surrounding lines or set replace_all=true.",
                    True,
                )
            updated = work.replace(old_text, new_text) if replace_all else work.replace(old_text, new_text, 1)
            if crlf:
                updated = updated.replace("\n", "\r\n")
            p.write_text(updated, encoding="utf-8", newline="")
            n = count if replace_all else 1
            return ToolOutcome(f"Replaced {n} occurrence(s) in {args['path']}", diff=(str(p), original, updated))

        if name == "write_file":
            p = resolve_path(cwd, args["path"])
            if p.is_dir():
                return ToolOutcome(f"Error: {args['path']} is a directory.", True)
            old = p.read_bytes().decode("utf-8", errors="replace") if p.is_file() else None
            content = str(args["content"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8", newline="")
            verb = "Overwrote" if old is not None else "Created"
            return ToolOutcome(f"{verb} {args['path']} ({len(content):,} chars, {content.count(chr(10)) + 1} lines)", diff=(str(p), old, content))

        if name == "run_command":
            workdir = resolve_path(cwd, args.get("workdir") or ".")
            if not workdir.is_dir():
                return ToolOutcome(f"Error: workdir is not a directory: {args.get('workdir')}", True)
            try:
                timeout = int(args.get("timeout_seconds") or COMMAND_TIMEOUT)
            except (TypeError, ValueError):
                timeout = COMMAND_TIMEOUT
            return run_shell(str(args["command"]), workdir, max(1, min(timeout, COMMAND_TIMEOUT_MAX)), cancel)

    except Exception as exc:  # noqa: BLE001 - every tool failure goes back to the model
        return ToolOutcome(f"Error: {type(exc).__name__}: {exc}", True)
    return ToolOutcome(f"Error: tool '{name}' is not implemented.", True)


def tool_kind_and_title(name: str, args: dict) -> tuple[str, str]:
    cmd = str(args.get("command", ""))
    return {
        "read_file": ("read", f"Read {args.get('path', '')}"),
        "edit_file": ("edit", f"Edit {args.get('path', '')}"),
        "write_file": ("edit", f"Write {args.get('path', '')}"),
        "list_files": ("search", f"List {args.get('path') or '.'}"),
        "search_files": ("search", f"Search `{args.get('query', '')}`"),
        "run_command": ("execute", f"Run `{cmd if len(cmd) < 120 else cmd[:117] + '...'}`"),
    }.get(name, ("other", name or "tool"))


def tool_locations(cwd: str, name: str, args: dict) -> list[dict]:
    if name in ("read_file", "edit_file", "write_file") and args.get("path"):
        try:
            loc: dict = {"path": str(resolve_path(cwd, str(args["path"])))}
            if name == "read_file" and args.get("start_line"):
                loc["line"] = int(args["start_line"])
            return [loc]
        except (ValueError, TypeError, OSError):
            return []
    return []


# --------------------------------------------------------------------------- prompt helpers


def extract_prompt_text(blocks: list[dict], cwd: str = "") -> str:
    parts: list[str] = []
    for b in blocks or []:
        bt = b.get("type")
        if bt == "text":
            parts.append(b.get("text", ""))
        elif bt == "resource" and isinstance(b.get("resource"), dict):
            res = b["resource"]
            if res.get("text"):
                parts.append(f"\n--- {res.get('uri', '')} ---\n{res['text']}\n")
        elif bt == "resource_link":
            uri = b.get("uri", "")
            if uri.startswith("file://"):
                try:
                    p = resolve_path(cwd, uri)
                    if p.is_file():
                        parts.append(f"\n--- {p} ---\n{p.read_text(encoding='utf-8', errors='replace')[:50000]}\n")
                        continue
                except (ValueError, OSError):
                    pass
            parts.append(f"[Attached: {uri}]")
        elif bt == "image":
            parts.append("[An image was attached, but this agent only sends text to the model.]")
    return "\n".join(p for p in parts if p).strip()


def find_instruction_files(base: Path) -> list[Path]:
    try:
        by_lower = {p.name.lower(): p for p in base.iterdir() if p.is_file()}
    except OSError:
        return []
    found = []
    for name in INSTRUCTION_FILES:
        p = by_lower.get(name.lower())
        if p is not None and p not in found:
            found.append(p)
    return found


def build_system_prompt(cwd: str, hop_limit: int) -> str:
    base = workspace_root(cwd)
    header = (
        "You are a coding agent running inside the Zed editor.\n"
        f"Workspace root: {base}\n"
        f"OS: {platform.system()} {platform.release()} | Date: {date.today().isoformat()}\n\n"
        "Tools: list_files, search_files, read_file, edit_file, write_file, run_command. "
        "Paths are relative to the workspace root.\n"
        "Guidelines:\n"
        "- Read a file before editing it. Prefer edit_file over write_file for existing files.\n"
        "- Use search_files to find code instead of reading many whole files.\n"
        "- Keep command output short (e.g. `cargo check --message-format short`, pipe through `tail`).\n"
        "- Commands cannot read interactive input; pass flags like `-y` where needed.\n"
        f"- You have up to {hop_limit} tool rounds per user message. For long tasks, work in steps and keep "
        "a short progress note (e.g. PROGRESS.md) so the work can be resumed.\n"
        "- When finished, reply with a short summary of what changed and anything left to do."
    )
    docs, used = [], 0
    for p in find_instruction_files(base):
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        text = text[: max(0, MAX_INSTRUCTION_CHARS - used)]
        used += len(text)
        docs.append(f"\n\n# Project instructions from {p.name}\n\n{text}")
        if used >= MAX_INSTRUCTION_CHARS:
            break
    return header + "".join(docs)


# --------------------------------------------------------------------------- history
#
# Provider-neutral history format stored in session files:
#   {"role": "user", "text": str}
#   {"role": "assistant", "text": str, "tool_calls": [{"id", "name", "args"}]}
#   {"role": "tool", "id": str, "name": str, "output": str, "is_error": bool}

INTERRUPTED = "(not executed: the previous turn was interrupted before this tool ran)"


def repair_history(hist: list[dict]) -> None:
    """Make sure every tool call has exactly one result and the history starts with a user message."""
    out: list[dict] = []
    pending: dict[str, str] = {}

    def flush() -> None:
        for tid, name in pending.items():
            out.append({"role": "tool", "id": tid, "name": name, "output": INTERRUPTED, "is_error": True})
        pending.clear()

    for m in hist:
        role = m.get("role")
        if role == "tool":
            if m.get("id") in pending:
                pending.pop(m["id"])
                out.append(m)
            continue
        flush()
        if role == "assistant":
            calls = [tc for tc in (m.get("tool_calls") or []) if tc.get("id")]
            m["tool_calls"] = calls
            if not (m.get("text") or "").strip() and not calls:
                continue
            out.append(m)
            for tc in calls:
                pending[tc["id"]] = tc.get("name", "")
        elif role == "user" and (m.get("text") or "").strip():
            out.append(m)
    flush()
    while out and out[0].get("role") != "user":
        out.pop(0)
    hist[:] = out


def _msg_chars(m: dict) -> int:
    n = len(m.get("text") or "") + len(m.get("output") or "")
    for tc in m.get("tool_calls") or []:
        n += len(json.dumps(tc.get("args") or {}))
    return n


def history_chars(hist: list[dict]) -> int:
    return sum(_msg_chars(m) for m in hist)


def trim_history(hist: list[dict], budget: int, keep_recent: int) -> tuple[int, int]:
    """Shrink old tool outputs and large tool arguments, oldest first, until under budget.

    Returns (items_trimmed, chars_freed). The newest `keep_recent` messages are never touched.
    """
    total = history_chars(hist)
    if total <= budget:
        return 0, 0
    trimmed, freed = 0, 0
    for m in hist[: max(0, len(hist) - keep_recent)]:
        if total <= budget:
            break
        if m.get("role") == "tool" and not m.get("trimmed") and len(m.get("output") or "") > 400:
            old = len(m["output"])
            m["output"] = f"[output trimmed to save context ({old:,} chars); re-run the tool if you need it again]"
            m["trimmed"] = True
            delta = old - len(m["output"])
        elif m.get("role") == "assistant":
            delta = 0
            for tc in m.get("tool_calls") or []:
                args = tc.get("args") or {}
                for key in ("content", "old_text", "new_text"):
                    val = args.get(key)
                    if isinstance(val, str) and len(val) > 400:
                        args[key] = f"[trimmed {len(val):,} chars]"
                        delta += len(val) - len(args[key])
        else:
            continue
        if delta > 0:
            total -= delta
            freed += delta
            trimmed += 1
    return trimmed, freed


def add_usage(sess: dict, usage: dict) -> None:
    if not usage:
        return
    total = sess.setdefault("usage", {})
    for k, v in usage.items():
        if isinstance(v, (int, float)):
            total[k] = total.get(k, 0) + int(v)


# --------------------------------------------------------------------------- sessions


class SessionStore:
    def __init__(self, directory: Path, legacy_import: Callable[[list], list]):
        self.dir = directory
        self.legacy_import = legacy_import
        self.sessions: dict[str, dict] = {}
        self.lock = threading.RLock()
        self.prefs_path = directory.parent / "prefs.json"

    def create(self, cwd: str, model: str, sid: str | None = None) -> tuple[str, dict]:
        sid = sid or str(uuid.uuid4())
        sess = {"format": 2, "model": model, "cwd": cwd, "messages": [], "usage": {}}
        with self.lock:
            self.sessions[sid] = sess
        self.save(sid)
        return sid, sess

    def get(self, sid: str) -> dict | None:
        if not sid:
            return None
        with self.lock:
            if sid in self.sessions:
                return self.sessions[sid]
            path = self.dir / f"{sid}.json"
            if not path.is_file():
                return None
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                log(f"could not read session {sid}: {exc}")
                return None
            if not isinstance(data, dict):
                return None
            if data.get("format") != 2:
                try:
                    data["messages"] = self.legacy_import(data.get("messages") or [])
                except Exception as exc:  # noqa: BLE001
                    log(f"could not import legacy history of {sid}: {exc}")
                    data["messages"] = []
                data["format"] = 2
            data.setdefault("messages", [])
            data.setdefault("usage", {})
            data.setdefault("cwd", "")
            self.sessions[sid] = data
            return data

    def save(self, sid: str) -> None:
        with self.lock:
            sess = self.sessions.get(sid)
            if sess is None:
                return
            snapshot = dict(sess)
            snapshot["messages"] = list(sess.get("messages") or [])
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                path = self.dir / f"{sid}.json"
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_text(json.dumps(snapshot), encoding="utf-8")
                os.replace(tmp, path)
            except (OSError, TypeError, ValueError) as exc:
                log(f"could not save session {sid}: {exc}")

    def last_model(self) -> str | None:
        try:
            return json.loads(self.prefs_path.read_text(encoding="utf-8")).get("last_model")
        except (OSError, json.JSONDecodeError, AttributeError):
            return None

    def set_last_model(self, model: str) -> None:
        try:
            self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
            self.prefs_path.write_text(json.dumps({"last_model": model}), encoding="utf-8")
        except OSError:
            pass


# --------------------------------------------------------------------------- agent

CORE_COMMANDS = [
    {"name": "help", "description": "Show agent commands"},
    {"name": "status", "description": "Show model, workspace, history size and token usage"},
    {"name": "clear", "description": "Clear this thread's history (keeps the thread and model)"},
    {"name": "compact", "description": "Trim old tool outputs from the history to free context"},
    {"name": "hops", "description": "Show or set the tool-round limit per message", "input": {"hint": "[number]"}},
]

CORE_HELP = [
    "- `/status`: model, workspace, history size, token usage",
    "- `/clear`: clear this thread's history",
    "- `/compact`: trim old tool outputs to free context",
    "- `/hops [n]`: show or set the tool-round limit per message",
]


class AcpAgent:
    """Runs the ACP server loop for one provider.

    A provider object must offer:
      label, name, version, sessions_dir, commands (list), help_lines (list)
      legacy_import(messages) -> neutral history
      list_models() -> [{"id", "name"}]
      default_model(models) -> id
      prepare(agent, sid, sess) -> bool      (ready to call the model?)
      describe(sess) -> str                  (one line for /status)
      handle_command(agent, sid, sess, cmd, args) -> bool
      complete(sess, system, history, tools, io: TurnIO) -> TurnResult
    """

    def __init__(self, provider: Any):
        self.p = provider
        self.store = SessionStore(provider.sessions_dir, provider.legacy_import)
        self.cancel_events: dict[str, threading.Event] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ---- helpers

    def _session_lock(self, sid: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(sid, threading.Lock())

    def notify_commands(self, sid: str) -> None:
        notify_update(sid, {
            "sessionUpdate": "available_commands_update",
            "availableCommands": CORE_COMMANDS + list(self.p.commands),
        })

    def refresh_models(self, sid: str, current: str) -> None:
        """Push the provider's current model list to the client (e.g. after a deploy) so the dropdown updates."""
        notify_update(sid, {
            "sessionUpdate": "config_option_update",
            "configOptions": self._config_options(self.p.list_models(), current),
        })

    def default_model(self, models: list[dict]) -> str:
        last = self.store.last_model()
        if last and last in {m["id"] for m in models}:
            return last
        return self.p.default_model(models)

    @staticmethod
    def _config_options(models: list[dict], current: str) -> list[dict]:
        opts = [{"value": m["id"], "name": m["name"]} for m in models]
        if current and current not in {m["id"] for m in models}:
            opts.insert(0, {"value": current, "name": current})
        return [{"id": "model", "name": "Model", "category": "model", "type": "select", "currentValue": current, "options": opts}]

    def _models_payload(self, models: list[dict], current: str) -> dict:
        return {
            "configOptions": self._config_options(models, current),
            "models": {
                "currentModelId": current,
                "availableModels": [{"modelId": m["id"], "name": m["name"]} for m in models],
            },
        }

    def _set_model(self, sid: str, model: str) -> dict | None:
        sess = self.store.get(sid)
        if sess is not None and model:
            sess["model"] = model
            self.store.save(sid)
            self.store.set_last_model(model)
        return sess

    # ---- ACP methods

    def handle(self, msg: dict) -> None:
        method, req_id, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method is None:
            return  # a response to a request we never send
        try:
            if method == "initialize":
                reply(req_id, {
                    "protocolVersion": params.get("protocolVersion", 1),
                    "agentInfo": {"name": self.p.name, "version": self.p.version},
                    "authMethods": [],
                    "agentCapabilities": {
                        "loadSession": True,
                        "promptCapabilities": {"embeddedContext": True},
                        "sessionCapabilities": {"resume": {}},
                    },
                })
            elif method == "authenticate":
                reply(req_id, {})
            elif method == "session/new":
                models = self.p.list_models()
                current = self.default_model(models)
                sid, _ = self.store.create(params.get("cwd") or "", current)
                reply(req_id, {"sessionId": sid, **self._models_payload(models, current)})
                self.notify_commands(sid)
            elif method in ("session/load", "session/resume"):
                sid = params.get("sessionId") or str(uuid.uuid4())
                models = self.p.list_models()
                sess = self.store.get(sid)
                if sess is None:
                    _, sess = self.store.create(params.get("cwd") or "", self.default_model(models), sid=sid)
                elif params.get("cwd"):
                    sess["cwd"] = params["cwd"]
                if method == "session/load":
                    self._replay(sid, sess)
                current = sess.get("model") or self.default_model(models)
                reply(req_id, self._models_payload(models, current))
                self.notify_commands(sid)
            elif method == "session/set_config_option":
                sid = params.get("sessionId", "")
                sess = self._set_model(sid, params.get("value", "")) if params.get("configId") == "model" else self.store.get(sid)
                models = self.p.list_models()
                current = (sess or {}).get("model") or self.default_model(models)
                reply(req_id, {"configOptions": self._config_options(models, current)})
            elif method == "session/set_model":
                self._set_model(params.get("sessionId", ""), params.get("modelId", ""))
                reply(req_id, {})
            elif method == "session/prompt":
                threading.Thread(target=self._prompt, args=(req_id, params), daemon=True).start()
            elif method == "session/cancel":
                ev = self.cancel_events.get(params.get("sessionId", ""))
                if ev is not None:
                    ev.set()
            elif req_id is not None:
                reply_error(req_id, -32601, f"Method not found: {method}")
        except Exception as exc:  # noqa: BLE001
            log(f"error handling {method}: {exc}\n{traceback.format_exc()}")
            if req_id is not None:
                reply_error(req_id, -32603, f"{type(exc).__name__}: {exc}")

    def _replay(self, sid: str, sess: dict) -> None:
        calls: dict[str, dict] = {}
        for m in sess.get("messages", []):
            role = m.get("role")
            if role == "user" and m.get("text"):
                notify_update(sid, {"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": m["text"]}})
            elif role == "assistant":
                if m.get("text"):
                    notify_update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": m["text"]}})
                for tc in m.get("tool_calls") or []:
                    calls[tc.get("id", "")] = tc
            elif role == "tool":
                tc = calls.get(m.get("id", ""), {"name": m.get("name", ""), "args": {}})
                kind, title = tool_kind_and_title(tc.get("name", ""), tc.get("args") or {})
                notify_update(sid, {
                    "sessionUpdate": "tool_call",
                    "toolCallId": m.get("id") or str(uuid.uuid4()),
                    "title": title,
                    "kind": kind,
                    "status": "failed" if m.get("is_error") else "completed",
                    "rawInput": tc.get("args") or {},
                    "content": [{"type": "content", "content": {"type": "text", "text": clip(m.get("output") or "", 2000)}}],
                })

    def _prompt(self, req_id, params: dict) -> None:
        sid = params.get("sessionId", "")
        try:
            sess = self.store.get(sid)
            if sess is None:
                reply_error(req_id, -32602, f"Unknown session: {sid}")
                return
            with self._session_lock(sid):
                stop = self._run_turn(sid, sess, params)
            reply(req_id, {"stopReason": stop})
        except Exception as exc:  # noqa: BLE001 - Zed must always get a reply
            log(f"prompt failed: {exc}\n{traceback.format_exc()}")
            notify_chunk(sid, f"\n**Internal agent error:** `{type(exc).__name__}: {exc}`\n")
            self.store.save(sid)
            reply(req_id, {"stopReason": "end_turn"})

    # ---- the agent loop

    def _run_turn(self, sid: str, sess: dict, params: dict) -> str:
        text = extract_prompt_text(params.get("prompt") or [], sess.get("cwd", ""))
        if not text:
            return "end_turn"
        if text.startswith("/") and self._command(sid, sess, text):
            return "end_turn"

        cancel = threading.Event()
        self.cancel_events[sid] = cancel
        io = TurnIO(sid, cancel)
        if not self.p.prepare(self, sid, sess):
            return "end_turn"

        hist = sess.setdefault("messages", [])
        repair_history(hist)
        hist.append({"role": "user", "text": text})
        user_index = len(hist) - 1
        self.store.save(sid)

        hop_limit = int(sess.get("max_hops") or MAX_TOOL_HOPS)
        system = build_system_prompt(sess.get("cwd", ""), hop_limit)
        hops, context_retried = 0, False

        while True:
            if cancel.is_set():
                self.store.save(sid)
                return "cancelled"
            trim_history(hist, CONTEXT_CHAR_BUDGET, KEEP_RECENT_MESSAGES)
            io.emitted = False
            try:
                result = self.p.complete(sess, system, hist, TOOL_SPECS, io)
            except Cancelled:
                self.store.save(sid)
                return "cancelled"
            except ProviderError as exc:
                if exc.kind == "context" and not context_retried:
                    context_retried = True
                    n, freed = trim_history(hist, CONTEXT_CHAR_BUDGET // 3, 4)
                    if n:
                        notify_chunk(sid, f"\n*(Context too long: trimmed {n} old tool outputs, ~{freed // 4:,} tokens. Retrying.)*\n")
                        continue
                notify_chunk(sid, f"\n**{self.p.label} error:** {exc}\n")
                if len(hist) - 1 == user_index and hist[-1].get("role") == "user":
                    hist.pop()  # nothing happened yet: drop the prompt so a resend doesn't duplicate it
                else:
                    notify_chunk(sid, "*(Progress so far is kept. Send `continue` to resume.)*\n")
                self.store.save(sid)
                return "end_turn"
            context_retried = False
            add_usage(sess, result.usage)

            calls = result.tool_calls
            if result.text.strip() or calls:
                hist.append({
                    "role": "assistant",
                    "text": result.text,
                    "tool_calls": [{"id": c.id, "name": c.name, "args": c.args if c.args is not None else {}} for c in calls],
                })
            self.store.save(sid)

            if not calls:
                if result.stop == "max_tokens":
                    notify_chunk(sid, "\n*(The model hit its output token limit. Send `continue` to let it finish.)*\n")
                elif result.stop == "refusal":
                    notify_chunk(sid, "\n*(The response was stopped by the provider's content filter or guardrail.)*\n")
                elif not result.text.strip():
                    notify_chunk(sid, "*(The model returned an empty response.)*\n")
                return "end_turn"

            hops += 1
            for i, call in enumerate(calls):
                if cancel.is_set():
                    for rest in calls[i:]:
                        hist.append({"role": "tool", "id": rest.id, "name": rest.name, "output": "(cancelled by the user)", "is_error": True})
                    self.store.save(sid)
                    return "cancelled"
                outcome = self._run_tool(sid, sess, call, cancel, truncated=result.stop == "max_tokens")
                hist.append({
                    "role": "tool", "id": call.id, "name": call.name,
                    "output": outcome.output or "(no output)", "is_error": outcome.is_error,
                })
            self.store.save(sid)

            if hops >= hop_limit:
                notify_chunk(
                    sid,
                    f"\n*(Paused after {hops} tool rounds, the limit for one message. "
                    "Send `continue` to keep going, or change the limit with `/hops <n>`.)*\n",
                )
                return "end_turn"

    def _run_tool(self, sid: str, sess: dict, call: ToolCall, cancel: threading.Event, truncated: bool) -> ToolOutcome:
        args = call.args or {}
        cwd = sess.get("cwd", "")
        kind, title = tool_kind_and_title(call.name, args)
        notify_update(sid, {
            "sessionUpdate": "tool_call",
            "toolCallId": call.id,
            "title": title,
            "kind": kind,
            "status": "in_progress",
            "rawInput": args,
            "locations": tool_locations(cwd, call.name, args),
        })
        if call.error:
            msg = f"Error: {call.error}."
            if truncated:
                msg += " The output token limit cut this call off; split large writes into several smaller edit_file/write_file calls."
            outcome = ToolOutcome(msg, True)
        else:
            outcome = execute_tool(cwd, call.name, args, cancel)

        content: list[dict] = []
        if outcome.diff and not outcome.is_error:
            path, old, new = outcome.diff
            if len(new) + len(old or "") <= MAX_DIFF_CHARS:
                content.append({"type": "diff", "path": path, "oldText": old, "newText": new})
        content.append({"type": "content", "content": {"type": "text", "text": clip(outcome.output, UI_OUTPUT_LIMIT)}})
        notify_update(sid, {
            "sessionUpdate": "tool_call_update",
            "toolCallId": call.id,
            "status": "failed" if outcome.is_error else "completed",
            "content": content,
        })
        return outcome

    # ---- slash commands

    def _command(self, sid: str, sess: dict, text: str) -> bool:
        try:
            parts = shlex.split(text)
        except ValueError:
            parts = text.split()
        if not parts:
            return False
        cmd, args = parts[0].lower(), parts[1:]
        hist = sess.setdefault("messages", [])

        if cmd == "/help":
            lines = [f"### {self.p.label} agent commands"] + CORE_HELP + list(self.p.help_lines)
            notify_chunk(sid, "\n".join(lines) + "\n")
            return True

        if cmd == "/status":
            u = sess.get("usage") or {}
            hops = int(sess.get("max_hops") or MAX_TOOL_HOPS)
            files = [p.name for p in find_instruction_files(workspace_root(sess.get("cwd", "")))]
            lines = [
                "### Session status",
                f"- **Model:** `{sess.get('model')}`",
                f"- **Provider:** {self.p.describe(sess)}",
                f"- **Workspace:** `{workspace_root(sess.get('cwd', ''))}`",
                f"- **Instruction files:** {', '.join(f'`{n}`' for n in files) or 'none'}",
                f"- **History:** {len(hist)} messages, ~{history_chars(hist) // 4:,} tokens "
                f"(old tool output is trimmed above ~{CONTEXT_CHAR_BUDGET // 4:,})",
                f"- **Tokens used in this thread:** input {u.get('input', 0):,} · output {u.get('output', 0):,} · "
                f"cache read {u.get('cache_read', 0):,} · cache write {u.get('cache_write', 0):,}",
                f"- **Tool-round limit per message:** {hops}",
            ]
            notify_chunk(sid, "\n".join(lines) + "\n")
            return True

        if cmd == "/clear":
            n = len(hist)
            sess["messages"] = []
            self.store.save(sid)
            notify_chunk(sid, f"Cleared {n} messages from this thread's history. The model starts fresh with your next message.\n")
            return True

        if cmd == "/compact":
            n, freed = trim_history(hist, 0, 6)
            self.store.save(sid)
            notify_chunk(sid, f"Trimmed {n} old tool outputs/arguments, freeing ~{freed // 4:,} tokens.\n")
            return True

        if cmd == "/hops":
            if args:
                try:
                    value = max(1, min(1000, int(args[0])))
                except ValueError:
                    notify_chunk(sid, "Usage: `/hops <number>`\n")
                    return True
                sess["max_hops"] = value
                self.store.save(sid)
                notify_chunk(sid, f"Tool-round limit for this thread set to **{value}**.\n")
            else:
                notify_chunk(sid, f"Tool-round limit for this thread: **{int(sess.get('max_hops') or MAX_TOOL_HOPS)}**.\n")
            return True

        return bool(self.p.handle_command(self, sid, sess, cmd, args))

    # ---- main loop

    def serve(self) -> None:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                log(f"invalid JSON from client: {exc}")
                continue
            if isinstance(msg, dict):
                self.handle(msg)
