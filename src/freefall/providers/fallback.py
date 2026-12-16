"""Planner fallback: try the next subscription when one runs out.

`provider_fallbacks = ["claude-code:sonnet", "qwen:qwen3.8-vl-flash"]` makes the
planner a chain. A turn that fails before writing anything (a usage limit, a
sign-in problem, a CLI that is not installed) is retried on the next planner
in the chain. After a usage limit, the planner that hit it is skipped for
`cooldown_s`, so later turns go straight to one that still works.
"""

from __future__ import annotations

import time
from typing import AsyncIterator, Callable, Sequence

from .base import Frame, Message, Provider, ProviderError, StreamTiming, ToolSpec

_LIMIT_WORDS = (
    "usage limit",
    "rate limit",
    "limit reached",
    "quota",
    "insufficient",
    "credit balance",
    "429",
    "402",
    "too many requests",
    "billing",
)


def is_limit(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in _LIMIT_WORDS)


# Shared across sessions: a limit hit in one task holds for the next.
_benched: dict[str, float] = {}


class FallbackProvider:
    supports_audio_in = False

    def __init__(
        self,
        specs: Sequence[str],
        make: Callable[[str], Provider],
        cooldown_s: float = 1800.0,
        log: Callable[[str], None] = lambda m: print(m, flush=True),
    ):
        if not specs:
            raise ValueError("a fallback chain needs at least one planner")
        self.specs = list(specs)
        self._make = make
        self._made: dict[str, Provider] = {}
        self.cooldown_s = cooldown_s
        self._log = log
        self.active = self._get(self.specs[0])
        self.timing = StreamTiming()

    def _get(self, spec: str) -> Provider:
        if spec not in self._made:
            self._made[spec] = self._make(spec)
        return self._made[spec]

    # The brain reads these from whichever planner answers this turn.
    @property
    def name(self) -> str:
        return self.active.name

    @property
    def supports_images(self) -> bool:
        return getattr(self.active, "supports_images", True)

    @property
    def coordinate_space(self) -> str:
        return getattr(self.active, "coordinate_space", "pixels")

    def order(self, now: float | None = None) -> list[str]:
        now = time.monotonic() if now is None else now
        ready = [s for s in self.specs if _benched.get(s, 0) <= now]
        return ready or list(self.specs)  # all benched: try them anyway

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        errors: list[str] = []
        for spec in self.order():
            try:
                provider = self._get(spec)
            except Exception as exc:  # not installed, no key
                errors.append(f"{spec}: {exc}")
                continue
            self.active = provider
            wrote = False
            try:
                async for chunk in provider.stream(messages, images=images, tools=tools, max_tokens=max_tokens):
                    wrote = True
                    self.timing = getattr(provider, "timing", self.timing)
                    yield chunk
                self.timing = getattr(provider, "timing", self.timing)
                return
            except ProviderError as exc:
                if wrote:
                    raise  # half a turn already ran: never replay it elsewhere
                text = str(exc)
                errors.append(f"{spec}: {text[:160]}")
                if is_limit(text):
                    _benched[spec] = time.monotonic() + self.cooldown_s
                self._log(f"planner {spec} failed ({text[:120]}); trying the next one")
        raise ProviderError("every planner failed: " + " | ".join(errors))


def chain(primary: str, fallbacks: Sequence[str]) -> list[str]:
    out: list[str] = []
    for s in [primary, *fallbacks]:
        if s and s not in out:
            out.append(s)
    return out
