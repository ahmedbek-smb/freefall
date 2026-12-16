"""Plans with the user's Claude plan through their own Claude Code CLI.

No API key: `claude -p` signs in with the user's Claude subscription. A cold
`claude -p` takes ~5 s to start, so one process is kept warm in the
background. Each planner turn uses a fresh warm process for exactly one
message (the brain sends the whole context every turn, as for ChatGPT), and a
new spare starts while that turn runs. The process gets no tools, no MCP
servers, no settings or CLAUDE.md files, and no API keys in its environment.
"""

from __future__ import annotations

import asyncio
import json
import os
from glob import glob
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import _SYSTEM_PATH, _path_dirs, _safe_owner, trusted_executable

INSTALL_HINT = (
    "Freefall could not find the Claude Code CLI. Install Claude Code "
    "(https://claude.com/claude-code) or the Claude desktop app, sign in once, then try again."
)

# What the CLI may see: enough to run and reach the network. Never API keys:
# ANTHROPIC_API_KEY would switch Claude Code from the plan to pay-as-you-go.
_ENV_KEEP = {
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "LANG",
    "TERM",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "https_proxy",
    "http_proxy",
    "no_proxy",
    "__CF_USER_TEXT_ENCODING",
}


def _candidates(home: Path) -> list[str]:
    out = [
        str(home / ".local/bin/claude"),
        str(home / ".claude/local/claude"),
        "/opt/homebrew/bin/claude",
        "/usr/local/bin/claude",
        str(home / ".npm-global/bin/claude"),
        str(home / ".bun/bin/claude"),
    ]
    # The CLI that ships with the Claude desktop app (newest first).
    support = home / "Library/Application Support/Claude"
    out += sorted(glob(str(support / "claude-code/*/claude.app/Contents/MacOS/claude")), reverse=True)
    out += sorted(glob(str(support / "claude-code-fixed/*/claude.app/Contents/MacOS/claude")), reverse=True)
    out += sorted(glob(str(home / ".nvm/versions/node/*/bin/claude")), reverse=True)
    return out


def find_claude(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to a trusted `claude` executable, or None. Looks only."""
    env = os.environ if env is None else env
    explicit = (getattr(config, "claude_bin", "") or env.get("FREEFALL_CLAUDE_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return trusted_executable(p) if os.path.isabs(p) else None
    paths = _candidates(home or Path.home()) + [os.path.join(d, "claude") for d in _path_dirs(env)]
    for p in paths:
        found = trusted_executable(p)
        if found:
            return found
    return None


def child_env(claude: str, env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ if env is None else env
    out = {k: v for k, v in env.items() if k in _ENV_KEEP or k.startswith("LC_")}
    path: list[str] = []
    for f in [os.path.dirname(claude), "/opt/homebrew/bin", "/usr/local/bin", *_SYSTEM_PATH]:
        if f not in path and os.path.isdir(f) and _safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    return out


def build_turn(messages: Sequence[Message], images: Sequence[Frame]) -> tuple[str, dict]:
    """(system prompt, one stream-json user message). Images go inline."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    content: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f.b64()}} for f in images
    ]
    content.append({"type": "text", "text": text or "Look at the screen and choose the next commands."})
    return system, {"type": "user", "message": {"role": "user", "content": content}}


DEBUG_LOG = Path.home() / "Library/Logs/Freefall/claude-turns.log"


def _debug(kind: str, text: str) -> None:
    """Turn text for debugging, only when that log file already exists."""
    if DEBUG_LOG.exists():
        with DEBUG_LOG.open("a") as f:
            f.write(f"===== {kind}\n{text}\n")


class _Warm:
    """One started `claude -p` process waiting for its single message."""

    def __init__(self, proc: asyncio.subprocess.Process, system: str):
        self.proc = proc
        self.system = system

    @property
    def alive(self) -> bool:
        return self.proc.returncode is None

    def kill(self) -> None:
        if self.proc.returncode is None:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass


SPAWN_SYSTEM = (
    "You are the planner of a Mac computer-use agent. Each message holds your instructions, "
    "then the request, with a screenshot. Follow those instructions exactly and reply only "
    "with the command lines they describe."
)

# One warm spare per CLI and model, shared by every session: a new task's
# first turn finds the process the last task started.
_spares: dict[str, "_Warm"] = {}
_pending: dict[str, asyncio.Task] = {}


class ClaudeCodeProvider:
    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "sonnet",
        *,
        claude_bin: str | None = None,
        workdir: str | None = None,
        turn_timeout_s: float = 90.0,
        argv_prefix: list[str] | None = None,
    ):
        self.model = model or "sonnet"
        self.name = f"claude-code:{self.model}"
        self.claude_bin = claude_bin
        self.workdir = workdir
        self.turn_timeout_s = turn_timeout_s
        self._argv_prefix = argv_prefix  # tests: a fake CLI
        self._key = f"{claude_bin or argv_prefix}|{self.model}"
        self.timing = StreamTiming()

    def argv(self, system: str) -> list[str]:
        if self._argv_prefix is not None:
            return [*self._argv_prefix, system]
        if not self.claude_bin:
            raise ProviderError(INSTALL_HINT)
        return [
            self.claude_bin,
            "-p",
            "--model",
            self.model,
            "--tools",
            "",
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--setting-sources",
            "",
            "--no-session-persistence",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--system-prompt",
            system or "You plan Mac actions.",
        ]

    async def _spawn(self, system: str) -> _Warm:
        if self.workdir:
            Path(self.workdir).mkdir(mode=0o700, parents=True, exist_ok=True)
        env = child_env(self.claude_bin) if self.claude_bin else None
        proc = await asyncio.create_subprocess_exec(
            *self.argv(system),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=self.workdir or None,
            env=env,
            limit=8 * 1024 * 1024,
        )
        return _Warm(proc, system)

    def _prewarm(self, system: str) -> None:
        key = self._key

        async def go() -> None:
            _spares[key] = await self._spawn(system)

        task = asyncio.ensure_future(go())
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        _pending[key] = task

    async def warm(self, system: str = SPAWN_SYSTEM) -> None:
        """Start the spare now (e.g. at brain start) so the first turn is fast."""
        if self._key not in _spares and self._key not in _pending:
            self._prewarm(system)

    async def _take(self, system: str) -> _Warm:
        task = _pending.pop(self._key, None)
        if task is not None:
            try:
                await task
            except Exception:
                pass
        spare = _spares.pop(self._key, None)
        if spare is not None and spare.alive and spare.system == system:
            return spare
        if spare is not None:
            spare.kill()
        return await self._spawn(system)

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        system, msg = build_turn(messages, images)
        if system:  # in the message, so every warm process is the same and fits any turn
            last = msg["message"]["content"][-1]
            last["text"] = f"{system}\n\n---\n\n{last['text']}"
        _debug("SEND", msg["message"]["content"][-1]["text"])
        warm = await self._take(SPAWN_SYSTEM)
        self._prewarm(SPAWN_SYSTEM)  # the next turn's process starts now
        proc = warm.proc
        wrote = False
        try:
            assert proc.stdin and proc.stdout
            proc.stdin.write((json.dumps(msg) + "\n").encode())
            await proc.stdin.drain()
            self.timing.mark_headers()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.turn_timeout_s
            text: list[str] = []
            while True:
                left = deadline - loop.time()
                if left <= 0:
                    raise TimeoutError
                raw = await asyncio.wait_for(proc.stdout.readline(), left)
                if not raw:
                    raise ProviderError("the Claude Code CLI stopped mid-turn")
                try:
                    e = json.loads(raw)
                except ValueError:
                    continue
                kind = e.get("type")
                if kind == "stream_event":
                    d = (e.get("event") or {}).get("delta") or {}
                    if d.get("type") == "text_delta" and d.get("text"):
                        self.timing.mark_token()
                        wrote = True
                        text.append(d["text"])
                        yield d["text"]
                elif kind == "assistant" and not wrote:
                    for block in (e.get("message") or {}).get("content") or []:
                        if block.get("type") == "text" and block.get("text"):
                            text.append(block["text"])
                elif kind == "result":
                    usage = e.get("usage") or {}
                    self.timing.input_tokens = usage.get("input_tokens")
                    self.timing.output_tokens = usage.get("output_tokens")
                    if e.get("is_error") or e.get("subtype") not in (None, "success"):
                        why = str(e.get("result") or e.get("subtype") or "unknown error")[:200]
                        raise ProviderError(f"Claude Code error: {why}")
                    _debug("REPLY", "".join(text))
                    if not wrote and "".join(text).strip():
                        self.timing.mark_token()
                        yield "".join(text)
                    break
        except TimeoutError as exc:
            raise ProviderError(f"the Claude Code turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            warm.kill()  # one message per process: the next turn starts clean
            self.timing.mark_done()

    async def close(self) -> None:
        task = _pending.pop(self._key, None)
        if task is not None:
            task.cancel()
        spare = _spares.pop(self._key, None)
        if spare is not None:
            spare.kill()


def create(model: str, config: Any) -> ClaudeCodeProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return ClaudeCodeProvider(
        model or "sonnet", claude_bin=find_claude(config), workdir=str(data_dir / "claude-workdir")
    )
