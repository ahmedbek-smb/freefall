"""Instant commands: a small English grammar matched before any model call.

    open <app or folder>       -> open "<name>"
    scroll up|down [N]         -> scroll X Y 0 DY   (N notches of 3 lines, default 3)
    scroll down a [full] page | page down | scroll up 2 pages | half a page
                               -> scroll X Y 0 DY   (a page is 85% of the frame height)
    next tab | previous tab    -> press control+tab | press control+shift+tab
    zoom in | zoom out         -> press cmd+= | press cmd+-   (ctrl on Windows and Linux)
    press <key chord>          -> press <chord>
    click | double click | right click   -> at the pointer
    type <text>                -> type "<text>"
    again | a little more      -> within 15 s of a scroll: the same scroll
                                  (a little more: half of it)
    another page | one more page -> the same scroll again within 15 s, else one page down

A match becomes ordinary command lines. The session runs them through the
safety gate and its mode (dry-run, background, drive) exactly like lines a
model wrote. Anything else, including a phrase that only looks like one of
these ("open the settings and turn on dark mode", "type a reply to Anna"),
returns None and goes to the model as before. No model, network or key is
needed for a match.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .act.keys import parse_combo
from .platforms import resolve_platform
from .commands import MAX_TYPE_CHARS, quote

REPEAT_WINDOW_S = 15.0
NOTCH_PX = 120  # one scroll notch: 3 lines of 40 px in screenshot space
DEFAULT_NOTCHES = 3
MAX_NOTCHES = 30
MAX_OPEN_CHARS = 60
PAGE_FRACTION = 0.85  # a page: this much of the frame height, so a little context stays
MAX_PAGES = 10

# Words that make a phrase a task for the model rather than an instant command.
_TASKY = re.compile(
    r"\b(and|then|in|into|on|onto|to|with|for|from|at|about|after|before|until|so|that|which|if)\b|[,;:!?]", re.I
)
_ARTICLE = re.compile(r"^(a|an|the|my|some|this|that|new)\b", re.I)
_OPEN_NAME = re.compile(r"^[\w .'&+~/-]+$")
_POLITE = re.compile(
    r"^(?:please\s+|hey\s+freefall[,\s]+|freefall[,\s]+|can you\s+|could you\s+|would you\s+|"
    r"(?:ok|okay|now|so|and|just|uh|um)[,\s]+|i want you to\s+|i'd like you to\s+|go ahead and\s+)+",
    re.I,
)

# Spoken shortcut phrases -> key chord (macOS; cmd becomes control elsewhere).
# Each runs in about a millisecond, with no model.
_SHORTCUTS: dict[str, tuple[str, ...]] = {}
for _phrases, _keys in (
    (("go back", "back", "previous page", "go to the previous page"), ("cmd", "[")),
    (("go forward", "forward", "next page"), ("cmd", "]")),
    (("reload", "refresh", "reload the page", "refresh the page", "reload page", "refresh page"), ("cmd", "r")),
    (("new tab", "open a new tab", "open new tab", "open a tab"), ("cmd", "t")),
    (("close tab", "close the tab", "close this tab", "close it"), ("cmd", "w")),
    (
        ("reopen tab", "reopen the tab", "reopen closed tab", "reopen the last tab", "undo close tab"),
        ("cmd", "shift", "t"),
    ),
    (("new window", "open a new window", "open new window"), ("cmd", "n")),
    (("close window", "close the window", "close this window"), ("cmd", "shift", "w")),
    (("copy", "copy that", "copy it", "copy this"), ("cmd", "c")),
    (("paste", "paste it", "paste that", "paste here"), ("cmd", "v")),
    (("cut", "cut that", "cut it"), ("cmd", "x")),
    (("undo", "undo that", "undo it"), ("cmd", "z")),
    (("redo", "redo that"), ("cmd", "shift", "z")),
    (("select all", "select everything"), ("cmd", "a")),
    (("save", "save it", "save this", "save the file"), ("cmd", "s")),
    (("find", "search the page", "find on page", "find on the page"), ("cmd", "f")),
    (
        (
            "pause",
            "play",
            "pause it",
            "play it",
            "resume",
            "pause the video",
            "play the video",
            "resume the video",
            "pause the music",
            "play the music",
            "stop the video",
        ),
        ("space",),
    ),
    (("mute", "mute it", "mute the video", "unmute", "unmute the video"), ("m",)),
    (
        ("full screen", "fullscreen", "go full screen", "make it full screen", "exit full screen"),
        ("cmd", "control", "f"),
    ),
    (("minimize", "minimize it", "minimize the window", "minimize this window"), ("cmd", "m")),
    (("hide", "hide it", "hide this app", "hide the app"), ("cmd", "h")),
    (("quit", "quit it", "quit the app", "quit this app"), ("cmd", "q")),
    (("switch app", "switch apps", "next app", "previous app", "last app", "switch back"), ("cmd", "tab")),
    (("scroll to the top", "go to the top", "top of the page", "scroll to top", "go to top"), ("cmd", "up")),
    (
        ("scroll to the bottom", "go to the bottom", "bottom of the page", "scroll to bottom", "go to bottom"),
        ("cmd", "down"),
    ),
    (("enter", "press enter", "submit", "send it", "hit enter"), ("return",)),
    (("escape", "cancel", "close the dialog", "close the popup"), ("escape",)),
    (("go to the address bar", "address bar", "focus the address bar"), ("cmd", "l")),
):
    for _p in _phrases:
        _SHORTCUTS[_p] = _keys

BROWSERS = {
    "safari",
    "google chrome",
    "chrome",
    "arc",
    "firefox",
    "microsoft edge",
    "brave browser",
    "chromium",
    "opera",
    "orion",
    "dia",
    "zen",
    "vivaldi",
    "safari technology preview",
}
_SITE = re.compile(
    r"^(?:go\s+to|open|visit|load|navigate\s+to|take\s+me\s+to)\s+(?:the\s+)?([a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?)$",
    re.I,
)
_SITE_NAME = re.compile(
    r"^(?:go\s+to|visit|take\s+me\s+to|open\s+up)\s+(?:the\s+)?([a-z0-9][a-z0-9 -]{1,30}?)(?:\s+website|\s+site)?$",
    re.I,
)
_SEARCH = re.compile(r"^(?:search(?:\s+google)?(?:\s+for)?|google|look\s+up|look\s+for|find\s+me)\s+(.{2,120})$", re.I)
_SCROLL = re.compile(
    r"^scroll\s+(up|down)(?:\s+(?:by\s+)?(\d{1,3})(?:\s+(?:times|notches|steps|lines))?|\s+(a\s+(?:little\s+)?bit|a\s+little|a\s+lot|more))?$",
    re.I,
)
_NUM = {"a": 1, "one": 1, "1": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_PAGE_SCROLL = re.compile(
    r"^(?:scroll|go|move)\s+(up|down)\s+(?:by\s+)?"
    r"(?:(half)\s+(?:a\s+|of\s+a\s+)?|(a|one|two|three|four|five|\d{1,2})\s+(?:full\s+|whole\s+|entire\s+)?)"
    r"(?:page|screen)s?$",
    re.I,
)
_PAGE_KEY = re.compile(r"^page\s+(up|down)$", re.I)
_ANOTHER_PAGE = re.compile(r"^(?:another|one\s+more|next)\s+(?:full\s+)?(?:page|screen)$|^another(?:\s+one)?$", re.I)
_TAB = re.compile(r"^(?:(?:go|switch)\s+to\s+)?(?:the\s+)?(next|previous|prev)\s+tab$", re.I)
_ZOOM = re.compile(r"^zoom\s+(in|out)$", re.I)
_CLICK = re.compile(r"^(?:(double|right)[\s-]?)?click(?:\s+(?:here|there|it|that))?$", re.I)
_REPEAT = re.compile(
    r"^(?:(again|once\s+more|one\s+more\s+time|keep\s+going|keep\s+scrolling|scroll\s+more|more)"
    r"|((?:a\s+)?(?:little|tiny|bit|wee)(?:\s+bit)?\s+more))$",
    re.I,
)


class InstantError(ValueError):
    """A matched command that cannot run here; the message is for the user."""


@dataclass(frozen=True)
class Intent:
    kind: str  # open | scroll | press | click | type | repeat | lines
    text: str = ""  # open: the name; type: the text
    keys: tuple[str, ...] = ()
    dx: int = 0
    dy: int = 0
    button: str = "left"
    count: int = 1
    scale: float = 1.0  # repeat: 1 = again, 0.5 = a little more
    pages: float = 0.0  # scroll: signed pages (down > 0); plan() turns it into pixels of the frame
    lines: tuple[str, ...] = ()  # lines: ready command lines (browser address bar)


def _clean(text: str) -> str:
    s = text.strip().replace("’", "'")
    s = _POLITE.sub("", s)
    s = re.sub(r",?\s+please[.!]*$", "", s, flags=re.I)
    return s.rstrip(" .!?").strip()


def _quoted(s: str) -> str | None:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'“":
        return s[1:-1]
    if len(s) >= 2 and s[0] == "“" and s[-1] == "”":
        return s[1:-1]
    return None


_APP_DIRS = ("/Applications", "/System/Applications", "/System/Applications/Utilities", "~/Applications")


def _app_keys() -> list[str]:
    import os

    keys = []
    for d in _APP_DIRS:
        try:
            names = os.listdir(os.path.expanduser(d))
        except OSError:
            continue
        keys += [re.sub(r"[^a-z0-9]", "", n[:-4].lower()) for n in names if n.endswith(".app")]
    return keys


def cut_app_name(spoken: str) -> bool:
    """True when `spoken` is only the start of a longer installed app's name
    ("activity" of Activity Monitor): the rest of the name is still coming."""
    key = re.sub(r"[^a-z0-9]", "", spoken.lower())
    keys = _app_keys()
    return bool(key) and key not in keys and any(k.startswith(key) for k in keys)


def installed_name(spoken: str) -> str:
    """The installed app a spoken name means: "text edit" -> "TextEdit",
    "activity monitor" -> "Activity Monitor". Unchanged when nothing matches."""
    import os

    key = re.sub(r"[^a-z0-9]", "", spoken.lower())
    if not key:
        return spoken
    for d in _APP_DIRS:
        try:
            names = os.listdir(os.path.expanduser(d))
        except OSError:
            continue
        for n in names:
            if n.endswith(".app") and re.sub(r"[^a-z0-9]", "", n[:-4].lower()) == key:
                return n[:-4]
    return spoken


def match(
    text: str,
    *,
    last_scroll: tuple[float, int, int] | None = None,
    now: float | None = None,
    platform: str | None = None,
    frontmost: str | None = None,
) -> Intent | None:
    """The instant command `text` asks for, or None (send it to the model).

    `last_scroll` is (time, dx, dy) of the last scroll that ran in this
    session; "again" and "a little more" match only within 15 s of it.
    `platform` (session.create; None: the brain's own OS): zoom uses ctrl off macOS.
    """
    if not isinstance(text, str) or "\n" in text.strip() or len(text) > MAX_TYPE_CHARS + 16:
        return None
    s = _clean(text)
    if not s:
        return None
    low = s.lower()
    mac = resolve_platform(platform) == "macos"

    keys = _SHORTCUTS.get(low)
    if keys is not None:
        if not mac:
            keys = tuple("control" if k == "cmd" else k for k in keys if not (k == "control" and "cmd" in keys))
        return Intent("press", keys=keys)

    # In a browser: sites and searches go through the address bar, no model.
    in_browser = (frontmost or "").strip().lower() in BROWSERS
    if in_browser:
        bar = "cmd+l" if mac else "control+l"
        m = _SITE.match(s)
        if m:
            return Intent("lines", lines=(f"press {bar}", "type " + quote(m.group(1)), "press return"))
        m = _SEARCH.match(s)
        if m and "\n" not in m.group(1):
            q = m.group(1).strip().strip("\"'")
            q = re.sub(
                r"\s+(?:in|on|with|using)\s+(?:the\s+)?(?:browser|google|" + "|".join(map(re.escape, BROWSERS)) + r")$",
                "",
                q,
                flags=re.I,
            )
            return Intent("lines", lines=(f"press {bar}", "type " + quote(q), "press return"))
        m = _SITE_NAME.match(s)
        if m and not _TASKY.search(m.group(1)) and m.group(1).lower() not in {"sleep", "bed", "work", "it"}:
            name = m.group(1).strip().lower().replace(" ", "")
            return Intent("lines", lines=(f"press {bar}", "type " + quote(name + ".com"), "press return"))
    verb, _, rest = s.partition(" ")
    verb = verb.lower()
    rest = rest.strip()

    if verb == "type" and rest:
        q = _quoted(rest)
        if q is not None:
            body = q
        else:
            # Unquoted: literal text only when it does not read like a task
            # ("type a reply to Anna" goes to the model; quote it to type it).
            body = rest
            if _ARTICLE.match(body) or _TASKY.search(body):
                return None
        if not body or len(body) > MAX_TYPE_CHARS or "\n" in body or not body.isprintable():
            return None
        return Intent("type", text=body)

    if verb == "open" and rest:
        name = re.sub(r"^(the|my)\s+", "", rest, flags=re.I).strip()
        name = re.sub(r"\s+(app|application)$", "", name, flags=re.I).strip()
        name = re.sub(r"\s+folder$", "", name, flags=re.I).strip()
        if (
            not name
            or len(name) > MAX_OPEN_CHARS
            or len(name.split()) > 4
            or not _OPEN_NAME.match(name)
            or _ARTICLE.match(name)
            or _TASKY.search(name)
            or name.lower() in {"tab", "window", "it", "this", "that", "up", "a new tab", "new tab"}
        ):
            return None
        if cut_app_name(name):
            return None  # "open activity": wait for "monitor"
        return Intent("open", text=installed_name(name))

    m = _SCROLL.match(low)
    if m:
        sign = 1 if m.group(1) == "down" else -1
        notches = DEFAULT_NOTCHES
        if m.group(2):
            notches = int(m.group(2))
            if not 1 <= notches <= MAX_NOTCHES:
                return None
        elif m.group(3):
            word = m.group(3)
            notches = 8 if "lot" in word else DEFAULT_NOTCHES if word == "more" else 1
        return Intent("scroll", dy=sign * notches * NOTCH_PX)

    m = _PAGE_SCROLL.match(low)
    if m:
        sign = 1 if m.group(1) == "down" else -1
        if m.group(2):
            return Intent("scroll", pages=sign * 0.5)
        n = _NUM.get(m.group(3)) or int(m.group(3))
        if not 1 <= n <= MAX_PAGES:
            return None
        return Intent("scroll", pages=float(sign * n))

    m = _PAGE_KEY.match(low)
    if m:
        return Intent("scroll", pages=1.0 if m.group(1) == "down" else -1.0)

    if _ANOTHER_PAGE.match(low):
        if last_scroll is not None and now is not None:
            t, dx, dy = last_scroll
            if 0 <= now - t <= REPEAT_WINDOW_S and (dx or dy):
                return Intent("repeat", dx=dx, dy=dy)
        if low.startswith("another") and "page" not in low and "screen" not in low:
            return None  # a bare "another" means nothing without a scroll just before
        return Intent("scroll", pages=1.0)

    m = _TAB.match(low)
    if m:
        keys = ("control", "tab") if m.group(1) == "next" else ("control", "shift", "tab")
        return Intent("press", keys=keys)

    m = _ZOOM.match(low)
    if m:
        shortcut = "cmd" if resolve_platform(platform) == "macos" else "control"  # ctrl on Windows and Linux
        return Intent("press", keys=(shortcut, "=") if m.group(1) == "in" else (shortcut, "-"))

    if verb == "press" and rest:
        chord = re.sub(r"^(the\s+)", "", rest, flags=re.I)
        chord = re.sub(r"\s+(key|keys)$", "", chord, flags=re.I).strip()
        words = chord.replace("+", " ").split()
        if not words or len(words) > 5:
            return None
        keys = parse_combo("+".join(words))
        if keys is None:
            return None
        return Intent("press", keys=tuple(keys))

    m = _CLICK.match(low)
    if m:
        modifier = m.group(1)
        if modifier == "double":
            return Intent("click", count=2)
        if modifier == "right":
            return Intent("click", button="right")
        return Intent("click")

    m = _REPEAT.match(low)
    if m and last_scroll is not None and now is not None:
        t, dx, dy = last_scroll
        if 0 <= now - t <= REPEAT_WINDOW_S and (dx or dy):
            return Intent("repeat", dx=dx, dy=dy, scale=0.5 if m.group(2) else 1.0)
    return None


def _scaled(v: int, k: float) -> int:
    """`v` times `k`, at least one 40 px line, same direction."""
    if not v:
        return 0
    return int(math.copysign(max(40, round(abs(v) * k)), v))


def plan(intent: Intent, width: int, height: int, pointer: tuple[int, int] | None = None) -> list[str]:
    """Command lines for `intent` on a frame of `width` x `height` pixels.

    `pointer` is the user's pointer in that frame's pixels, or None when it
    is unknown or outside the frame. Scrolls land at the pointer when known
    (the pointer then does not jump), else at the frame centre. A click
    needs the pointer.
    """
    if width <= 0 or height <= 0:
        raise InstantError("no screen frame yet")
    if pointer is not None and not (0 <= pointer[0] < width and 0 <= pointer[1] < height):
        pointer = None
    x, y = pointer if pointer is not None else (width // 2, height // 2)
    k = intent.kind
    if k == "scroll":
        dy = intent.dy
        if intent.pages:
            dy = int(math.copysign(max(NOTCH_PX, round(abs(intent.pages) * height * PAGE_FRACTION)), intent.pages))
        return [f"scroll {x} {y} {intent.dx} {dy}"]
    if k == "repeat":
        return [f"scroll {x} {y} {_scaled(intent.dx, intent.scale)} {_scaled(intent.dy, intent.scale)}"]
    if k == "press":
        return ["press " + "+".join(intent.keys)]
    if k == "type":
        return ["type " + quote(intent.text)]
    if k == "open":
        return ["open " + quote(intent.text)]
    if k == "lines":
        return list(intent.lines)
    if k == "click":
        if pointer is None:
            raise InstantError(
                "Point at what to click, then hold the talk keys and say “click”: "
                "the pointer is not over the screen Freefall sees."
            )
        if intent.count == 2:
            return [f"double {x} {y}"]
        return [f"click {x} {y}" + (" right" if intent.button == "right" else "")]
    raise InstantError(f"unknown instant command {k!r}")


def pointer_in_frame(gx: float, gy: float, frame, displays: dict) -> tuple[int, int] | None:
    """Global Quartz point -> pixels of `frame`, or None when outside it.

    A cropped frame (target-app capture) carries `region` [x, y, w, h] in
    global points; a whole-display frame maps through its display's origin
    and size from `session.create`.
    """
    if not (isinstance(gx, (int, float)) and isinstance(gy, (int, float)) and math.isfinite(gx) and math.isfinite(gy)):
        return None
    region = frame.meta.get("region")
    if isinstance(region, list) and len(region) == 4 and all(isinstance(v, (int, float)) for v in region):
        ox, oy, w_pt, h_pt = region
    else:
        d = displays.get(frame.meta.get("display"))
        if not d:
            return None
        try:
            ox, oy = float(d["origin"][0]), float(d["origin"][1])
            w_pt, h_pt = float(d["width_pt"]), float(d["height_pt"])
        except (KeyError, IndexError, TypeError, ValueError):
            return None
    if not (w_pt > 0 and h_pt > 0):
        return None
    lx, ly = gx - ox, gy - oy
    if not (0 <= lx < w_pt and 0 <= ly < h_pt):
        return None
    return int(lx * frame.width / w_pt), int(ly * frame.height / h_pt)
