"""Codex voice: the ChatGPT plan's realtime voice as Freefall's ears and mouth.

The Codex CLI (signed in with ChatGPT) can open a realtime voice session on
the user's subscription: protocol v3 over WebRTC, set up through the
app-server's `thread/realtime/start`. No API key is involved.

    mic PCM (app) -> WebRTC audio -> voice model (OpenAI)
    voice model   -> "oai-events" data channel: live transcripts, and a
                     `delegation.created` item for each request
    delegation    -> Freefall runs it (instant commands, then the planner)
    task result   -> `thread/realtime/appendText` -> the voice says it
    voice audio   -> WebRTC audio -> app speaker (when replies are spoken)

Codex also starts its own agent turn for every delegation; Freefall does the
work itself, so that turn is interrupted as soon as it starts.

Needs `aiortc` in the brain's environment.
"""

from __future__ import annotations

import asyncio
import fractions
import json
import re
import os
import shutil
import sys
import time
from typing import Any

import numpy as np

from .base import resample_pcm16

DEBUG_LOG = __import__("pathlib").Path.home() / "Library/Logs/Freefall/voice-events.log"
RATE = 48_000  # WebRTC (Opus) side
APP_RATE = 24_000  # Freefall's client side
FRAME = 960  # 20 ms at 48 kHz
EARLY_S = 0.45  # quiet after the last word before an instant command runs
QUIET_S = 1.0  # quiet after the last word before any other request runs
TRAILING_S = 1.8  # ...when the words so far end mid-phrase ("draw a little", "go to")
MIN_WORDS = 2  # shorter non-command fragments ("But", "Yeah") never become tasks
EXTEND_S = 1.5  # words this soon after a request always extend it
REPORT_VOICE_S = 8.0  # how long the voice may speak after a task result
CONTINUE_S = 6.0  # words this soon after a request left open extend it
_CONT_WORDS = re.compile(r"^(?:and|then|also|plus|after that|but)\b", re.I)
_OPEN_ENDS = {
    "a",
    "an",
    "the",
    "to",
    "and",
    "or",
    "but",
    "of",
    "for",
    "with",
    "in",
    "on",
    "at",
    "my",
    "your",
    "some",
    "little",
    "can",
    "could",
    "you",
    "then",
    "so",
    "that",
    "this",
    "is",
    "it",
    "like",
    "um",
    "uh",
}


def mid_phrase(text: str) -> bool:
    words = text.lower().replace(",", " ").split()
    return bool(words) and words[-1].strip(".?!") in _OPEN_ENDS


VOICE_PROMPT = (
    "You are Freefall, a fast voice assistant that operates the user's Mac for them. "
    "Hand every request to act on the computer to the client immediately, even mid-sentence requests, "
    "and never refuse one: the client sees the screen and does the work. "
    "Do not describe what you are going to do. Acknowledge in at most three words, or stay silent. "
    "When a task result arrives, tell the user the outcome in one short sentence. "
    "Never claim something is done before its result arrives. Speak the user's language."
)


def codex_path() -> str | None:
    from ..providers.chatgpt import find_codex

    return find_codex()


class _MicTrack:
    """An aiortc audio track fed with the app's mic PCM (paced in real time)."""

    def __new__(cls):
        from aiortc import MediaStreamTrack

        class Track(MediaStreamTrack):
            kind = "audio"

            def __init__(self):
                super().__init__()
                self.buf = np.zeros(0, np.int16)
                self.pts = 0
                self.t0: float | None = None

            def feed(self, pcm48: bytes) -> None:
                self.buf = np.concatenate([self.buf, np.frombuffer(pcm48, np.int16)])
                if len(self.buf) > RATE * 2:  # never lag more than 2 s behind the mic
                    self.buf = self.buf[-RATE:]

            async def recv(self):
                from av import AudioFrame

                if self.t0 is None:
                    self.t0 = time.monotonic()
                wait = self.t0 + self.pts / RATE - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                elif wait < -0.5:  # fell behind (sleep, load): restart the clock
                    self.t0 = time.monotonic() - self.pts / RATE
                if len(self.buf) >= FRAME:
                    chunk, self.buf = self.buf[:FRAME], self.buf[FRAME:]
                else:
                    chunk = np.zeros(FRAME, np.int16)
                f = AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
                f.sample_rate = RATE
                f.pts = self.pts
                f.time_base = fractions.Fraction(1, RATE)
                self.pts += FRAME
                return f

        return Track()


class _Rpc:
    """Line-delimited JSON-RPC to `codex app-server`."""

    def __init__(self, proc):
        self.proc = proc
        self.pending: dict[int, asyncio.Future] = {}
        self.notes: asyncio.Queue[dict] = asyncio.Queue()
        self.n = 0
        self.reader = asyncio.create_task(self._read())

    async def _read(self):
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                for f in self.pending.values():
                    if not f.done():
                        f.set_exception(ConnectionError("codex app-server exited"))
                await self.notes.put({"method": "_exit"})
                return
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "id" in m and m["id"] in self.pending and "method" not in m:
                f = self.pending.pop(m["id"])
                if not f.done():
                    f.set_result(m)
            elif "method" in m:
                await self.notes.put(m)

    async def call(self, method: str, params: dict, timeout: float = 30) -> dict:
        self.n += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[self.n] = fut
        self.proc.stdin.write((json.dumps({"id": self.n, "method": method, "params": params}) + "\n").encode())
        await self.proc.stdin.drain()
        m = await asyncio.wait_for(fut, timeout)
        if "error" in m:
            raise ConnectionError(f"{method}: {m['error'].get('message', m['error'])}")
        return m.get("result") or {}

    def notify(self, method: str) -> None:
        self.proc.stdin.write((json.dumps({"method": method}) + "\n").encode())


class _Info:
    max_fps = 0.0
    audio_rate = APP_RATE
    prefers_crops = False

    def __init__(self, model: str):
        self.model = model or "v3"
        self.name = f"codex-voice:{self.model}"


class CodexVoiceAgent:
    """Stands in for LiveAgent in the session (feed_audio, close, cancel_tools,
    backend.name). Requests reach the session as `voice_request(text)`."""

    def __init__(self, session, model: str = "", *, speak: bool = True):
        self.s = session
        self.backend = _Info(model)
        self.speak = speak
        self.proc = None
        self.rpc: _Rpc | None = None
        self.pc = None
        self.dc = None
        self.mic = None
        self.thread_id = ""
        self.loops: list[asyncio.Task] = []
        self.user_text = ""
        self.agent_text = ""
        self.speaking_until = 0.0  # half duplex: the mic is muted while the voice plays
        # Only task results are spoken: the voice's fillers ("Mm-hmm", "On it")
        # mid-request would mute the mic and cost the user's next words.
        self.voice_open_until = 0.0
        self.closed = False
        self.started_t = time.monotonic()
        self.handoffs = 0
        # Requests come from the word stream, not the voice service's turns
        # (it splits a sentence at pauses): words since the last request...
        self.pending = ""
        self.gen = 0
        # ...and the last request, which words said right after extend.
        self.last_req = ""
        self.last_req_t = -1e9

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        from aiortc import RTCPeerConnection, RTCSessionDescription

        codex = codex_path() or shutil.which("codex")
        if not codex:
            raise RuntimeError("Codex CLI not found: install the ChatGPT app or the Codex CLI")
        cwd = os.path.expanduser("~/Library/Application Support/Freefall")
        os.makedirs(cwd, exist_ok=True)
        from ..providers.chatgpt import child_env

        self.proc = await asyncio.create_subprocess_exec(
            codex,
            "app-server",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=cwd,
            env=child_env(codex),
            limit=1 << 24,
        )
        self.rpc = rpc = _Rpc(self.proc)
        await rpc.call(
            "initialize",
            {"clientInfo": {"name": "freefall", "version": "1"}, "capabilities": {"experimentalApi": True}},
        )
        rpc.notify("initialized")
        th = await rpc.call(
            "thread/start",
            {"ephemeral": True, "cwd": cwd},  # a model override here stops handoffs
        )
        self.thread_id = th["thread"]["id"]

        self.pc = pc = RTCPeerConnection()
        self.mic = _MicTrack()
        pc.addTrack(self.mic)
        self.dc = dc = pc.createDataChannel("oai-events")
        dc.on("message", self._on_dc)
        pc.on("track", self._on_track)
        await pc.setLocalDescription(await pc.createOffer())
        await rpc.call(
            "thread/realtime/start",
            {
                "threadId": self.thread_id,
                "version": "v3",
                "outputModality": "audio",
                "transport": {"type": "webrtc", "sdp": pc.localDescription.sdp},
                "prompt": VOICE_PROMPT,
                "clientManagedHandoffs": True,
                "includeStartupContext": False,
            },
        )
        answer = None
        deadline = time.monotonic() + 30
        while answer is None:
            m = await asyncio.wait_for(rpc.notes.get(), max(0.1, deadline - time.monotonic()))
            method = m.get("method")
            if method == "thread/realtime/sdp":
                answer = m["params"]["sdp"]
            elif method in ("thread/realtime/error", "thread/realtime/closed", "_exit"):
                raise RuntimeError((m.get("params") or {}).get("message") or "Codex voice did not start")
        await pc.setRemoteDescription(RTCSessionDescription(answer, "answer"))
        self.loops = [asyncio.create_task(self._notes())]
        log(f"codex voice ready in {time.monotonic() - self.started_t:.1f} s")

    async def close(self) -> None:
        self.closed = True
        for t in self.loops:
            if t is not asyncio.current_task():
                t.cancel()
        if self.rpc and self.thread_id:
            try:
                await self.rpc.call("thread/realtime/stop", {"threadId": self.thread_id}, timeout=3)
            except Exception:
                pass
        if self.pc is not None:
            try:
                await self.pc.close()
            except Exception:
                pass
        if self.proc is not None and self.proc.returncode is None:
            self.proc.kill()

    def cancel_tools(self) -> None:
        pass

    # ------------------------------------------------------------------- audio
    def feed_audio(self, pcm: bytes) -> None:
        """Client mic PCM16 24 kHz."""
        if self.mic is None:
            return
        if time.monotonic() < self.speaking_until:
            pcm = bytes(len(pcm))  # its own voice on the speakers is not the user
        self.mic.feed(resample_pcm16(pcm, APP_RATE, RATE))

    def _on_track(self, track) -> None:
        if track.kind != "audio":
            return

        async def pump():
            while not self.closed:
                try:
                    frame = await track.recv()
                except Exception:
                    return
                a = frame.to_ndarray()
                if a.dtype != np.int16:
                    a = (np.clip(a, -1, 1) * 32767).astype(np.int16)
                ch = len(frame.layout.channels)
                mono = a.reshape(-1, ch).mean(axis=1).astype(np.int16) if ch > 1 else a.reshape(-1)
                if np.abs(mono).max(initial=0) < 200:
                    continue
                if time.monotonic() > self.voice_open_until:
                    continue  # a filler, not a result: not played, mic stays open
                pcm = resample_pcm16(mono.tobytes(), frame.sample_rate, APP_RATE)
                self.speaking_until = time.monotonic() + len(pcm) / 2 / APP_RATE + 0.35
                if self.speak:
                    await self.s.emit_media(3, pcm)

        self.loops.append(asyncio.create_task(pump()))

    # ------------------------------------------------------------------ events
    def _on_dc(self, message) -> None:
        if DEBUG_LOG.exists():  # touch ~/Library/Logs/Freefall/voice-events.log to record raw events
            with DEBUG_LOG.open("a") as f:
                f.write(f"{time.monotonic():.3f} {str(message)[:400]}\n")
        try:
            ev = json.loads(message)
        except (TypeError, ValueError):
            return
        t = self.loops and asyncio.get_running_loop().create_task(self._event(ev))
        if t:
            self.loops.append(t)
            t.add_done_callback(lambda x: x in self.loops and self.loops.remove(x))

    async def _event(self, ev: dict[str, Any]) -> None:
        s = self.s
        kind = ev.get("type", "")
        if kind == "turn.created":
            turn = ev.get("turn") or {}
            if turn.get("role") == "user":
                await s.emit("live.activity", who="user", active=True)
            else:
                self.agent_text = turn.get("transcript", "")
        elif kind == "input_transcript.added":
            chunk = (ev.get("item") or {}).get("text", "")
            if not chunk:
                return
            self.pending += chunk
            self.user_text = (self.user_text + chunk)[-400:]
            await s.emit("live.transcript", role="user", text=self.user_text.strip(), final=False)
            self.gen += 1
            t = asyncio.create_task(self._check(self.gen))
            self.loops.append(t)
            t.add_done_callback(lambda x: x in self.loops and self.loops.remove(x))
        elif kind == "output_transcript.added":
            self.agent_text += (ev.get("item") or {}).get("text", "")
            await s.emit("live.transcript", role="agent", text=self.agent_text.strip()[-400:], final=False)
        elif kind == "turn.done":
            turn = ev.get("turn") or {}
            if turn.get("role") == "user":
                await s.emit("live.activity", who="user", active=False)
            else:
                await s.emit("live.transcript", role="agent", text=self.agent_text.strip()[-400:], final=True)
        elif kind == "delegation.created":
            self.handoffs += 1  # the transcript stream already carries the request
        elif kind == "error":
            err = ev.get("error") or {}
            log(f"codex voice error: {err.get('message') or err}")

    def _continues(self, pending: str, now: float) -> bool:
        """Words said soon after a request extend it rather than start a new
        one when the last request was left open ("Open TextEdit, | make a new
        document...") or the new words obviously continue it ("and then...")."""
        if not self.last_req or now - self.last_req_t > CONTINUE_S:
            return False
        if now - self.last_req_t < EXTEND_S:
            return True  # the words only paused: still the same request
        last = self.last_req.rstrip()
        first = pending.lstrip()[:1]
        return (
            last.endswith((",", ";", ":", "-"))
            or first in ",;:-"
            or (first.islower() and first.isalpha())
            or mid_phrase(last)
            or bool(_CONT_WORDS.match(pending.strip()))
        )

    async def _check(self, gen: int) -> None:
        """Hand the words over once they stop: EARLY_S for a whole instant
        command ("go back", "open Notes"), QUIET_S for anything else,
        TRAILING_S when they stop mid-phrase."""
        text = self.pending.strip()
        quick = self.s.instant_ready(text)
        await asyncio.sleep(EARLY_S if quick else TRAILING_S if mid_phrase(text) else QUIET_S)
        if gen != self.gen or not self.pending.strip():
            return  # more words came
        now = time.monotonic()
        pending = self.pending.strip()
        if self._continues(pending, now):
            sep = "" if pending[:1] in ",.;:!?-" else " "
            request = f"{self.last_req.rstrip()}{sep}{pending}"
        elif quick or len(pending.split()) >= MIN_WORDS:
            request = pending
        else:
            return  # "uh", "But": keep it; it joins the next words
        self.pending = ""
        self.last_req, self.last_req_t = request, now
        self.user_text = ""
        await self.s.emit("live.transcript", role="user", text=request[-400:], final=True)
        log(f"codex voice ({'instant' if quick and request == pending else 'heard'}): {request!r}")
        await self.s.voice_request(request)

    async def _notes(self) -> None:
        rpc = self.rpc
        while not self.closed:
            m = await rpc.notes.get()
            method = m.get("method")
            p = m.get("params") or {}
            if method == "turn/started" and p.get("threadId") == self.thread_id:
                # Codex's own agent would act too; Freefall does the work.
                tid = (p.get("turn") or {}).get("id")
                if tid:
                    asyncio.create_task(self._interrupt(tid))
            elif method in ("thread/realtime/closed", "_exit") or (
                method == "thread/realtime/error" and "closed" in str(p.get("message", "")).lower()
            ):
                log(f"codex voice closed: {p.get('reason') or p.get('message') or method}")
                if not self.closed:
                    asyncio.create_task(self.s.live_stop(disconnected=True))
                return
            elif method == "thread/realtime/error":
                log(f"codex voice: {p.get('message')}")

    async def _interrupt(self, turn_id: str) -> None:
        try:
            await self.rpc.call("turn/interrupt", {"threadId": self.thread_id, "turnId": turn_id}, timeout=5)
        except Exception:
            pass

    # ----------------------------------------------------------------- results
    async def report(self, text: str) -> None:
        """Tell the voice how a task went; it says so in a sentence."""
        if self.closed or not self.rpc or not text:
            return
        self.voice_open_until = time.monotonic() + REPORT_VOICE_S
        try:
            await self.rpc.call(
                "thread/realtime/appendText",
                {"threadId": self.thread_id, "role": "developer", "text": f"Task result: {text[:600]}"},
                timeout=5,
            )
        except Exception as exc:
            log(f"codex voice report failed: {exc}")

    def summary(self) -> dict[str, Any]:
        return {"provider": self.backend.name, "handoffs": self.handoffs}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
