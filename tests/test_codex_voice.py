"""Codex voice front end: requests come from the word stream (not the voice
service's turns), once the words stop; words that continue a request extend
it; fragments never become tasks."""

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
    return cv.CodexVoiceAgent(session)


async def words(a, *chunks, turn=None):
    if turn:
        await a._event({"type": "turn.created", "turn": {"id": turn, "role": "user", "transcript": ""}})
    for w in chunks:
        await a._event({"type": "input_transcript.added", "item": {"text": w}})


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(cv, "EARLY_S", 0.02)
    monkeypatch.setattr(cv, "QUIET_S", 0.05)
    monkeypatch.setattr(cv, "TRAILING_S", 0.3)
    monkeypatch.setattr(cv, "EXTEND_S", 0)


def test_quiet_after_words_hands_the_request_over_once(fast):
    s = Session()

    async def run():
        a = agent(s)
        await words(a, "Open", " Safari", " please", turn="t1")
        await asyncio.sleep(0.15)
        await a._event({"type": "delegation.created", "item": {"content": [{"type": "input_text", "text": "x"}]}})
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == ["Open Safari please"]


def test_instant_commands_fire_sooner_than_requests(monkeypatch):
    monkeypatch.setattr(cv, "EARLY_S", 0.02)
    monkeypatch.setattr(cv, "QUIET_S", 5)
    s = Session(instant={"go back"})

    async def run():
        await words(agent(s), "go", " back")
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == ["go back"]


def test_waits_longer_when_the_words_stop_mid_phrase(fast):
    s = Session()

    async def run():
        a = agent(s)
        await words(a, "Can", " you", " draw", " a", " little")
        await asyncio.sleep(0.1)
        assert s.requests == []
        await words(a, " clock")
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == ["Can you draw a little clock"]


def test_one_word_fragments_never_become_tasks_alone(fast):
    s = Session()

    async def run():
        await words(agent(s), "But")
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == []


def test_a_sentence_split_across_turns_still_arrives_whole(fast):
    s = Session(instant={"Open TextEdit,"})

    async def run():
        a = agent(s)
        await words(a, "Open", " TextEdit,", turn="t1")
        await asyncio.sleep(0.1)  # the instant command runs mid-sentence
        await words(a, " make", " a", " new", " document", turn="t2")  # the service started a new turn
        await asyncio.sleep(0.15)

    asyncio.run(run())
    assert s.requests == ["Open TextEdit,", "Open TextEdit, make a new document"]


def test_a_new_command_after_a_finished_one_stands_alone(fast):
    s = Session(instant={"Open Notes.", "Open Safari."})

    async def run():
        a = agent(s)
        await words(a, "Open", " Notes.")
        await asyncio.sleep(0.1)
        await words(a, "Open", " Safari.")
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == ["Open Notes.", "Open Safari."]


def test_words_right_after_a_request_extend_it(fast, monkeypatch):
    monkeypatch.setattr(cv, "EXTEND_S", 5)
    s = Session()

    async def run():
        a = agent(s)
        await words(a, "write", " a", " note", " with", " three", " bullet", " points")
        await asyncio.sleep(0.1)
        await words(a, ". Title", " bold", " and", " bigger", turn="t2")
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == [
        "write a note with three bullet points",
        "write a note with three bullet points. Title bold and bigger",
    ]


def test_a_leading_comma_continues_the_last_request(fast, monkeypatch):
    monkeypatch.setattr(cv, "EXTEND_S", 0)
    s = Session(instant={"Open text edit"})

    async def run():
        a = agent(s)
        await words(a, "Open", " text", " edit")
        await asyncio.sleep(0.1)
        await words(a, ", make a", " new", " document")
        await asyncio.sleep(0.1)

    asyncio.run(run())
    assert s.requests == ["Open text edit", "Open text edit, make a new document"]
