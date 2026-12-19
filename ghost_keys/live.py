"""Live typing: words go into the front app while you type, not after a sentence is accepted.

The reader keeps reading the whole open sentence, so a later tap can still change an earlier word.
A word is sent once the next word has begun. When the reading of a sent word changes, the fewest
Backspaces needed are sent and the rest is typed again. A closed sentence is locked.
`send(back, text)` does the real typing (see keys.py); this module only decides what to send.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Step:
    back: int
    text: str


def settled(reading: str, closed: bool = False) -> str:
    """What must be on screen for a reading of the open sentence: every word but the one still being typed."""
    words = reading.split()
    if closed:
        return " ".join(words) + " " if words else ""
    return " ".join(words[:-1]) + " " if len(words) > 1 else ""


def edit(typed: str, want: str) -> Step:
    """Backspace back to the first difference, then type the rest."""
    same = 0
    while same < len(typed) and same < len(want) and typed[same] == want[same]:
        same += 1
    return Step(len(typed) - same, want[same:])


class Live:
    def __init__(self, send: Callable[[Step], None], hold: int | None = None):
        self.send, self.hold = send, hold
        self.typed = ""             # what the open sentence has put on screen
        self._locked: list[str] = []

    @property
    def locked(self) -> str:
        return "".join(self._locked)

    def _go(self, step: Step) -> None:
        if not step.back and not step.text:
            return
        try:
            self.send(step)
        except Exception:
            self.reset()            # the screen is unknown now: start fresh, nothing is retyped
            raise

    def read(self, reading: str, closed: bool = False) -> None:
        want = settled(reading, closed)
        if self.hold is not None:   # only the last `hold` sent words may still change
            keep = self.typed.split()
            fixed = max(0, len(keep) - self.hold)
            head = " ".join(keep[:fixed]) + (" " if fixed else "")
            if fixed and not want.startswith(head):
                rest = want.split()[fixed:]
                want = head + " ".join(rest) + (" " if rest else "")
        step = edit(self.typed, want)
        self.typed = want
        if closed:
            if self.typed:
                self._locked.append(self.typed)
            self.typed = ""
        self._go(step)

    def wipe_locked(self) -> None:
        """The wipe deleted a word that is already in a closed sentence."""
        if not self._locked:
            return
        last = self._locked.pop()
        words = last.split()[:-1]
        rest = " ".join(words) + " " if words else ""
        if rest:
            self._locked.append(rest)
        self._go(edit(last, rest))

    def reset(self) -> None:
        self.typed, self._locked = "", []
