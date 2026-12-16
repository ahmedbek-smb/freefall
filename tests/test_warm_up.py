import asyncio

import pytest

import freefall.providers as providers
from freefall import server
from freefall.config import Config

pytestmark = pytest.mark.warm_up


def test_warm_up_skips_providers_that_bill_per_token(monkeypatch):
    called = []
    monkeypatch.setattr(providers, "get_provider", lambda *a, **k: called.append(a))
    asyncio.run(server.warm_up_planner(Config(provider="openrouter:x/y")))
    assert called == []


def test_warm_up_sends_one_tiny_codex_turn(monkeypatch, capsys):
    seen = []

    class Fake:
        async def stream(self, messages, max_tokens=800, **_):
            seen.append((messages, max_tokens))
            yield 'done "ok"'

    monkeypatch.setattr(providers, "get_provider", lambda spec, cfg: Fake())
    asyncio.run(server.warm_up_planner(Config(provider="chatgpt:gpt-6.1-terra")))
    assert len(seen) == 1 and seen[0][1] == 20
    assert "planner warmed up" in capsys.readouterr().out


def test_warm_up_failure_never_raises(monkeypatch, capsys):
    def boom(spec, cfg):
        raise RuntimeError("no codex")

    monkeypatch.setattr(providers, "get_provider", boom)
    asyncio.run(server.warm_up_planner(Config(provider="chatgpt:")))
    assert "warm-up failed" in capsys.readouterr().out
