"""Wake word for hands-free listening ("Freefall, open Safari").

With the microphone always open, anything said near the Mac is heard: a
video, a call, someone else in the room. A spoken request only becomes a task
when it starts with the wake word, so nothing reaches the planner by accident.
The wake word alone ("Freefall.") arms the next utterance for a few seconds.
"""

from __future__ import annotations

import re

# Speech-to-text writes "Freefall" as "free fall", "free-fall", "Freefall's"...
_VARIANTS = {
    "freefall": r"free[\s-]*fall(?:'?s)?",
}
_FILLER = r"(?:(?:hey|hi|ok|okay|yo|so|um|uh)[\s,.!]+)?"
_TAIL = r"(?:[\s,.!?:;-]+|$)"


def _pattern(wake: str) -> re.Pattern[str]:
    key = re.sub(r"[\s-]+", "", wake.strip().lower())
    body = _VARIANTS.get(key) or r"[\s-]*".join(re.escape(w) for w in wake.split())
    return re.compile(rf"^\s*{_FILLER}{body}{_TAIL}", re.IGNORECASE)


def strip_wake(text: str, wake: str) -> str | None:
    """The request after the wake word ("" when only the wake word was said),
    or None when `text` does not start with it. An empty `wake` accepts every
    utterance as it is."""
    if not wake.strip():
        return text.strip()
    m = _pattern(wake).match(text or "")
    if m is None:
        return None
    return text[m.end() :].strip()
