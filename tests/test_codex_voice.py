"""Codex voice front end: requests reach the session once, reflexes fire on
quiet, and Codex's own agent turn is not what acts."""

import asyncio

import pytest

pytest.importorskip("aiortc")

from freefall.live import codex_voice as cv  # noqa: E402


class Session:
    def __init__(self, instant=()):
        self.requests = []
        self.instant = set(instant)

    async def emit(self, *a, **k):
        pass

    async def emit_media(self, *a):
        pass

    async def voice_request(self, text):
        self.requests.append(text.strip())

    def instant_ready(self, text):
        return text.strip() in self.instant


def agent(session):
    a = cv.CodexVoiceAgent(session)
    a.loops = [None]  # started
    return a


async def say(a, turn, *words):
    await a._event({"type": "turn.created", "turn": {"id": turn, "role": "user", "transcript": ""}})
    for w in words:
        await a._event({"type": "input_transcript.added", "item": {"text": w}})


def test_quiet_after_words_hands_the_request_over_once(monkeypatch):
    monkeypatch.setattr(cv, "QUIET_S", 0.05)
    s = Session()

    async def run():
        a = agent(s)
        await say(a, "t1", "Open", " Safari", " please")
        await asyncio.sleep(0.15)
        # the voice model's own handoff for the same turn is not run twice
        await a._event(
            {
                "type": "delegation.created",
                "item": {"content": [{"type": "input_text", "text": "Open Safari please"}], "user_bidi_turn_id": "t1"},
            }
        )

    asyncio.run(run())
    assert s.requests == ["Open Safari please"]


def test_instant_commands_fire_sooner_than_requests(monkeypatch):
    monkeypatch.setattr(cv, "EARLY_S", 0.02)
    monkeypatch.setattr(cv, "QUIET_S", 5)
    s = Session(instant={"go back"})

    async def run():
        a = agent(s)
        await say(a, "t1", "go", " back")
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == ["go back"]


def test_a_handoff_before_the_quiet_wins(monkeypatch):
    monkeypatch.setattr(cv, "QUIET_S", 5)
    s = Session()

    async def run():
        a = agent(s)
        await say(a, "t1", "search", " for", " cats")
        await a._event(
            {
                "type": "delegation.created",
                "item": {"content": [{"type": "input_text", "text": "search for cats"}], "user_bidi_turn_id": "t1"},
            }
        )

    asyncio.run(run())
    assert s.requests == ["search for cats"]


def test_waits_longer_when_the_words_stop_mid_phrase(monkeypatch):
    monkeypatch.setattr(cv, "QUIET_S", 0.02)
    monkeypatch.setattr(cv, "TRAILING_S", 0.3)
    s = Session()

    async def run():
        a = agent(s)
        await say(a, "t1", "Can", " you", " draw", " a", " little")
        await asyncio.sleep(0.1)
        assert s.requests == []  # "draw a little..." is not a request yet
        await a._event({"type": "input_transcript.added", "item": {"text": " clock"}})
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == ["Can you draw a little clock"]


def test_one_word_fragments_never_become_tasks(monkeypatch):
    monkeypatch.setattr(cv, "QUIET_S", 0.01)
    s = Session()

    async def run():
        a = agent(s)
        await say(a, "t1", "But")
        await asyncio.sleep(0.05)
        await a._event(
            {
                "type": "delegation.created",
                "item": {"content": [{"type": "input_text", "text": "But"}], "user_bidi_turn_id": "t1"},
            }
        )
        await a._fallback("t1", "But")

    asyncio.run(run())
    assert s.requests == []
