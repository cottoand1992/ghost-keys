"""Typing on the desk: frames in, keypresses out. No camera and no window here, so it runs in tests too.

- Taps are read as whole sentences by the decoder; each word is typed once the next word begins (live.py).
- A pause of 1.6 s ends the sentence, as in Noboard.
- Wipe left with one hand: delete the last word.     Wipe right: Return.
- Left hand pulls back toward you: arm Command. The next single tap picks the letter, shown for half a second,
  then sent if it is on the safe list. A wipe left in that half second cancels.   Right hand pulls back: Tab.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .decoder import Decoder
from .gestures import BACK, LEFT, RIGHT, Wipe
from .keys import SAFE_COMMAND
from .layout import nearest
from .live import Live
from .taps import Detector

PAUSE, MAX_TAPS, SOLID = 1600, 200, .15
ARMED_FOR, PREVIEW, CHOOSE, CLEAR = 3000, 500, 200, .5


@dataclass
class Shortcut:
    letter: str
    at: float          # frame time it fires


@dataclass
class Session:
    model: dict
    decoder: Decoder
    out: object                      # keys.Keys or keys.Recorder
    hold: int | None = None
    taps: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    text: str = ""                   # reading of the open sentence
    said: str = ""
    armed: float | None = None       # frame time Command was armed
    pending: Shortcut | None = None
    choices: list = field(default_factory=list)

    def __post_init__(self):
        self.detector = Detector(self.model)
        self.live = Live(self.out, hold=self.hold)
        self.wipes = {d: Wipe(d) for d in (LEFT, RIGHT, BACK)}
        self.wiped, self.last_tap = -float("inf"), None

    # ------------------------------------------------------------ helpers
    def context(self) -> str:
        return " ".join(p for p in self.parts if p)

    def caption(self) -> str:
        return " ".join(p for p in (self.context(), self.text) if p)

    def say(self, msg):
        self.said = msg

    def _read(self):
        self.text = self.decoder.decode(self.taps, self.context())["text"] if self.taps else ""
        self.live.read(self.text)

    def close_sentence(self):
        if self.taps or self.text:
            self.live.read(self.text, closed=True)
            self.parts.append(self.text)
        self.taps, self.text = [], ""

    def new_paragraph(self):
        self.close_sentence()
        self.parts = []                    # the next sentence starts with a capital

    def delete_word(self):
        """Port of Noboard's deleteWord: drop taps until the reading has one word less."""
        count = lambda s: len(s.split())   # noqa: E731
        n = count(self.text)
        if n:
            word = self.text.split()[-1]
            while self.taps and count(self.text) >= n:
                self.taps.pop()
                self.text = self.decoder.decode(self.taps, self.context())["text"] if self.taps else ""
            self.live.read(self.text)
            self.say(f'Deleted "{word}".')
        else:
            part = next((i for i in range(len(self.parts) - 1, -1, -1) if self.parts[i]), None)
            if part is None:
                return
            words = self.parts[part].split()
            self.parts[part] = " ".join(words[:-1])
            self.live.wipe_locked()
            self.say(f'Deleted "{words[-1]}".')

    # ------------------------------------------------------------ frames
    def push(self, frame):
        t = frame["t"]
        fresh = [x for x in self.detector.push(frame) if x["t"] > self.wiped]
        typed_at = (fresh[-1] if fresh else self.taps[-1] if self.taps else self.last_tap or {"t": t})["t"]
        if fresh:
            self.last_tap = fresh[-1]
        gone = None
        for d, w in self.wipes.items():
            hit = w.push(frame, typed_at)
            if hit and not gone:
                gone = (d, hit)
        if gone:
            d, hit = gone
            self.wiped = t
            self.taps = [x for x in self.taps if x["t"] < hit["from"] - 60]
            fresh = []
            self.detector.go[hit["side"]].rehome()
            self._gesture(d, hit["side"], t)
        if self.pending and t >= self.pending.at:
            self._fire()
        if self.armed is not None and self.pending is None and not self.choices and t - self.armed > ARMED_FOR:
            self.armed = None
            self.say("Command off.")
        if self.armed is not None and self.pending is None:
            # One key alone has no words to check it: take only clear taps, and the strongest of the first 200 ms.
            self.choices += [x for x in fresh if x["finger"] and x["conf"] >= CLEAR]
            fresh = []
            if self.choices and t - self.choices[0]["t"] > CHOOSE + self.detector.lag + 300:
                best = max(self.choices, key=lambda x: x["conf"] if x["t"] - self.choices[0]["t"] <= CHOOSE else -1)
                self.choices = []
                letter = nearest(best["x"], best["y"]).char
                if letter in SAFE_COMMAND:
                    self.pending = Shortcut(letter, t + PREVIEW)
                    self.say(f"Cmd+{letter.upper()}? Wipe left to cancel.")
                else:
                    self.armed = None
                    self.say(f"Cmd+{letter.upper()} is not on the safe list. Command off.")
        if fresh:
            self.taps += fresh
            self._read()
        solid = [x for x in self.taps if x["conf"] > SOLID]
        if (solid and t - solid[-1]["t"] > PAUSE) or len(self.taps) > MAX_TAPS:
            self.close_sentence()

    def _gesture(self, d, side, t):
        if d == LEFT:
            if self.pending or self.armed is not None:
                self.pending, self.armed, self.choices = None, None, []
                self.say("Command cancelled.")
            else:
                self.delete_word()
        elif d == RIGHT:
            self.new_paragraph()
            self.out.named("return")
            self.say("Return.")
        elif d == BACK and side == "L":
            self.close_sentence()
            self.armed, self.pending, self.choices = t, None, []
            self.say("Command is on: tap one key.")
        elif d == BACK and side == "R":
            self.close_sentence()
            self.out.named("tab")
            self.say("Tab.")

    def _fire(self):
        letter = self.pending.letter
        self.pending, self.armed = None, None
        self.out.command(letter)
        self.say(f"Sent Cmd+{letter.upper()}.")
