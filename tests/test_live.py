import pytest

from ghost_keyboard.live import Live, Step, edit, settled


class Screen:
    def __init__(self):
        self.text, self.steps = "", []

    def __call__(self, step):
        self.steps.append(step)
        self.text = self.text[:len(self.text) - step.back] + step.text


def test_helpers():
    assert settled("the quick bro") == "the quick "
    assert settled("the") == ""
    assert settled("the quick brown", True) == "the quick brown "
    assert settled("  ", True) == ""
    assert edit("the quick ", "the quack ") == Step(4, "ack ")
    assert edit("café ", "cafe ") == Step(2, "e ")


def test_words_follow_and_get_fixed():
    s = Screen(); live = Live(s)
    for r in ["t", "th", "the", "the q", "the quick", "the quick b"]:
        live.read(r)
    assert s.text == "the quick "
    live.read("the quack brown f")
    assert s.text == "the quack brown " and s.steps[-1] == Step(4, "ack brown ")
    live.read("the quick brown fox", closed=True)
    assert s.text == "the quick brown fox "
    live.read("jumps over")
    assert s.text == "the quick brown fox jumps "
    live.read("")                         # the wipe removed the open words
    live.read("", closed=True)
    live.wipe_locked()                    # then a word of the closed sentence
    assert s.text == "the quick brown " and live.locked == "the quick brown "


def test_hold():
    s = Screen(); live = Live(s, hold=1)
    live.read("one two three four")
    live.read("one too three fore five")
    assert s.text == "one two three fore "


def test_failed_send_resets():
    def boom(step): raise OSError("no access")
    live = Live(boom)
    with pytest.raises(OSError):
        live.read("a b c")
    assert live.typed == ""
