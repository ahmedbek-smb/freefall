import pytest

from freefall.audio.wake import strip_wake


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Freefall, open Safari.", "open Safari."),
        ("Hey Freefall open Safari", "open Safari"),
        ("free fall scroll down", "scroll down"),
        ("Free-fall: next tab", "next tab"),
        ("Okay, freefall, press cmd+t", "press cmd+t"),
        ("Freefall.", ""),
        ("Freefall", ""),
        ("open Safari", None),
        ("I watched a freefall video", None),
        ("freefalling is fun", None),
    ],
)
def test_strip_wake(text, expected):
    assert strip_wake(text, "freefall") == expected


def test_empty_wake_word_accepts_everything():
    assert strip_wake(" open Safari ", "") == "open Safari"


def test_custom_wake_word():
    assert strip_wake("Hey computer, scroll down", "computer") == "scroll down"
    assert strip_wake("Hey Jarvis open mail", "hey jarvis") == "open mail"
