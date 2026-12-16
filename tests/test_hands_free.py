"""Hands-free: the client keeps the mic open (input.audio.mode) and the brain
cuts utterances with its VAD; only speech after the wake word becomes a task."""

import asyncio

from test_server import HEADER, client, send, until

CHUNK = 960  # 20 ms of PCM16 at 24 kHz
VOICED = b"\x00\x10\x00\xf0" * (CHUNK // 4)
SILENT = b"\x00" * CHUNK


async def say(ws, seq):
    """300 ms of speech, then 800 ms of quiet (ends the utterance)."""
    for chunk in [VOICED] * 15 + [SILENT] * 40:
        seq += 1
        await ws.send(HEADER.pack(2, 0, seq) + chunk)
    return seq


def fake_stt(monkeypatch, texts):
    heard = []

    class STT:
        name = "fake:script"

        async def transcribe(self, pcm, rate):
            heard.append(len(pcm))
            return texts[len(heard) - 1]

    monkeypatch.setattr("freefall.server.session.make_stt", lambda *a, **kw: STT())
    return heard


def test_everything_heard_becomes_a_task_by_default(monkeypatch):
    fake_stt(monkeypatch, ["search for fish"])

    async def run():
        async with client() as (ws, s):
            await send(ws, "input.audio.mode", hands_free=True)
            await say(ws, 0)
            task = await until(ws, "task.updated")
            assert task["title"].lower().startswith("search for fish"), task

    asyncio.run(run())


def test_only_speech_after_the_wake_word_becomes_a_task(monkeypatch):
    heard = fake_stt(monkeypatch, ["what a nice day", "Freefall, search for cats"])

    async def run():
        async with client() as (ws, s):
            s.cfg.wake_word = "freefall"
            await send(ws, "input.audio.mode", hands_free=True)
            seq = await say(ws, 0)
            await asyncio.sleep(0.1)
            await say(ws, seq)
            task = await until(ws, "task.updated")
            assert task["title"].lower().startswith("search for cats"), task

    asyncio.run(run())
    assert len(heard) == 2


def test_wake_word_alone_arms_the_next_utterance(monkeypatch):
    fake_stt(monkeypatch, ["Freefall.", "search for dogs"])

    async def run():
        async with client() as (ws, s):
            s.cfg.wake_word = "freefall"
            await send(ws, "input.audio.mode", hands_free=True)
            seq = await say(ws, 0)
            label = await until(ws, "computer.label.updated", label="Yes?")
            assert label
            await asyncio.sleep(0.05)
            await say(ws, seq)
            task = await until(ws, "task.updated")
            assert task["title"].lower().startswith("search for dogs"), task

    asyncio.run(run())


def test_push_to_talk_still_works_when_hands_free_is_off(monkeypatch):
    fake_stt(monkeypatch, ["search for birds"])

    async def run():
        async with client() as (ws, s):
            await send(ws, "input.audio.mode", hands_free=True)
            await send(ws, "input.audio.mode", hands_free=False)
            await ws.send(HEADER.pack(2, 0, 1) + VOICED * 5)
            await send(ws, "input.audio.end")
            task = await until(ws, "task.updated")
            assert task["title"].lower().startswith("search for birds"), task

    asyncio.run(run())
