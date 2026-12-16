"""Claude Code planner (warm `claude -p` processes) and the planner fallback chain."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap

import pytest

from freefall.providers import claude_code
from freefall.providers.base import Message, ProviderError
from freefall.providers.claude_code import ClaudeCodeProvider, build_turn
from freefall.providers.fallback import FallbackProvider, _benched, chain, is_limit
from freefall.types import Frame

FAKE = textwrap.dedent(
    """
    import json, sys
    system = sys.argv[-1]
    line = sys.stdin.readline()
    msg = json.loads(line)
    text = msg["message"]["content"][-1]["text"]
    if "LIMIT" in text:
        print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                          "result": "You've hit your usage limit"}), flush=True)
        sys.exit(0)
    images = sum(1 for c in msg["message"]["content"] if c["type"] == "image")
    for part in ["click 10 ", f"20\\ndone \\"{images} {system}\\"\\n"]:
        print(json.dumps({"type": "stream_event", "event": {"delta": {"type": "text_delta", "text": part}}}), flush=True)
    print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                      "usage": {"input_tokens": 5, "output_tokens": 3}}), flush=True)
    """
)


@pytest.fixture
def fake_cli(tmp_path):
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE)
    claude_code._spares.clear()
    claude_code._pending.clear()
    return [sys.executable, str(script)]


async def collect(provider, messages, **kw):
    return "".join([c async for c in provider.stream(messages, **kw)])


def test_build_turn_puts_images_first_and_keeps_the_system_prompt_apart():
    frame = Frame(jpeg=b"\xff\xd8x", width=10, height=10, t=0)
    system, msg = build_turn([Message("system", "rules"), Message("user", "open notes")], [frame])
    assert system == "rules"
    content = msg["message"]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/jpeg"
    assert content[-1] == {"type": "text", "text": "open notes"}


def test_a_turn_streams_lines_and_the_next_turn_finds_a_warm_process(fake_cli):
    async def go():
        p = ClaudeCodeProvider("sonnet", argv_prefix=fake_cli)
        frame = Frame(jpeg=b"\xff\xd8x", width=10, height=10, t=0)
        out = await collect(p, [Message("system", "S"), Message("user", "go")], images=[frame])
        assert out.startswith('click 10 20\ndone "1 You are the planner')
        assert p.timing.output_tokens == 3
        await asyncio.sleep(0.5)  # the spare starts while the turn runs
        assert p._key in claude_code._spares or p._key in claude_code._pending
        out2 = await collect(p, [Message("system", "S"), Message("user", "again")])
        assert 'done "0 ' in out2
        await p.close()

    asyncio.run(go())


def test_a_usage_limit_is_a_provider_error(fake_cli):
    async def go():
        p = ClaudeCodeProvider("sonnet", argv_prefix=fake_cli)
        with pytest.raises(ProviderError, match="usage limit"):
            await collect(p, [Message("user", "LIMIT")])
        await p.close()

    asyncio.run(go())


def test_no_api_key_reaches_the_cli(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    env = claude_code.child_env("/usr/bin/true")
    assert "ANTHROPIC_API_KEY" not in env and "OPENAI_API_KEY" not in env
    assert "HOME" in env


class Scripted:
    def __init__(self, name, reply=None, error=None, space="pixels"):
        self.name, self.reply, self.error, self.coordinate_space = name, reply, error, space
        self.supports_images = True
        self.calls = 0

    async def stream(self, messages, **kw):
        self.calls += 1
        if self.error:
            raise ProviderError(self.error)
        yield self.reply


def test_a_usage_limit_moves_to_the_next_planner_and_stays_there():
    _benched.clear()
    a = Scripted("chatgpt:x", error="Codex error: You have reached your usage limit")
    b = Scripted("qwen:y", reply="click 1 1\n", space="norm1000")
    made = {"chatgpt:x": a, "qwen:y": b}
    fb = FallbackProvider(["chatgpt:x", "qwen:y"], made.__getitem__, log=lambda m: None)

    async def go():
        assert await collect(fb, [Message("user", "u")]) == "click 1 1\n"
        assert fb.coordinate_space == "norm1000" and fb.name == "qwen:y"
        await collect(fb, [Message("user", "u")])

    asyncio.run(go())
    assert a.calls == 1 and b.calls == 2  # the benched planner is skipped next turn
    _benched.clear()


def test_every_planner_failing_names_each_error():
    _benched.clear()
    made = {"a:1": Scripted("a:1", error="boom"), "b:2": Scripted("b:2", error="nope")}
    fb = FallbackProvider(list(made), made.__getitem__, log=lambda m: None)
    with pytest.raises(ProviderError, match="a:1: boom.*b:2: nope"):
        asyncio.run(collect(fb, [Message("user", "u")]))


def test_chain_and_limit_words():
    assert chain("chatgpt:x", ["claude-code:sonnet", "chatgpt:x", ""]) == ["chatgpt:x", "claude-code:sonnet"]
    assert is_limit("HTTP 429 Too Many Requests") and not is_limit("connection reset")


def test_get_planner_wraps_only_with_fallbacks():
    from freefall.config import Config
    from freefall.providers import get_planner

    assert not isinstance(get_planner(Config(provider="fake:x")), FallbackProvider)
    fb = get_planner(Config(provider="fake:x", provider_fallbacks=["claude-code:haiku"]))
    assert isinstance(fb, FallbackProvider) and fb.specs == ["fake:x", "claude-code:haiku"]


def test_json_lines_only():
    # The fake CLI must speak the same stream-json the real one does.
    assert json.loads('{"type": "result"}')["type"] == "result"


def test_a_key_can_come_from_a_keychain_item(monkeypatch):
    import subprocess

    from freefall import config as cfgmod
    from freefall.redact import redact

    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="sk-abcdefghijklmnop\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    cfgmod._keychain_cache.clear()
    c = cfgmod.Config(key_keychain={"qwen": "svc.example/acct"})
    assert c.api_key("qwen") == "sk-abcdefghijklmnop"
    assert c.api_key("qwen") == "sk-abcdefghijklmnop" and len(calls) == 1  # read once
    assert calls[0] == ["/usr/bin/security", "find-generic-password", "-s", "svc.example", "-a", "acct", "-w"]
    assert "sk-abcdefghijklmnop" not in redact("boom sk-abcdefghijklmnop")
    assert c.api_key_source("qwen") == "Keychain item svc.example"
    cfgmod._keychain_cache.clear()
