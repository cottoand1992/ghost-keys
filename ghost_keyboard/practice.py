"""Practice: rounds of frames and key presses, kept on disk, and the lessons that make them.

Ported from Noboard's app.js (training and desk lessons), train/store.js and train/worker.js (MIT).

- Keyboard lessons: type the shown sentence on your real keyboard in view of the camera. The keys say what was pressed.
- Desk lessons: type it on the bare desk. The sentence is known, so the taps are laid along it (taps.align).
- Every 8th sentence asks you not to type for 8 s: that teaches what is NOT a tap.
"""
from __future__ import annotations

import gzip
import json
import pickle
import random
import time
from pathlib import Path

from . import taps as T
from .decoder import Decoder
from .gestures import LEFT, Wipe
from .layout import BY_CHAR

HOME = Path.home() / ".ghost-keyboard"
SENTENCES = Path(__file__).resolve().parent.parent / "data" / "sentences.txt"
PER_ROUND, STILL_EVERY, STILL_MS, MAX_FRAMES = 4, 8, 8000, 60000
STILL = ["Do not type. Rest your fingers on the keys.", "Do not type. Lift your hands and hover.",
         "Do not type. Wiggle your fingers in the air.", "Do not type. Slide your hands around, then come back."]


def labelled(r) -> int:
    return sum(1 for p in r["presses"] if p["char"] in BY_CHAR)


# ---------------------------------------------------------------- disk
def save_round(r, home: Path = HOME) -> Path:
    d = home / "practice"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{int(time.time() * 1000)}-{'desk' if r.get('desk') else 'keys'}.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(r, f, separators=(",", ":"))
    return path


def load_rounds(home: Path = HOME) -> list[dict]:
    out = []
    for path in sorted((home / "practice").glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            out.append(json.load(f))
    return out


def choose(rounds):
    """Port of train/worker.js practice(): newest first, desk rounds count three times until there is plenty."""
    rounds = list(reversed(rounds))
    desk = [r for r in rounds if r.get("desk")]
    enough = sum(labelled(r) for r in desk) > 2000           # then the keyboard adds nothing and only costs time
    out, frames = [], 0
    for r in (desk if enough else rounds):
        if frames < MAX_FRAMES:
            out += [r] * (3 if r.get("desk") and not enough else 1)
            frames += len(r["frames"])
    if not out:
        raise T.TrainingError("No practice yet. Run a keyboard lesson first.")
    return out


def fit(home: Path = HOME, trees=500) -> dict:
    model = T.train(choose(load_rounds(home)), trees=trees)
    save_model(model, home)
    return model


def save_model(model, home: Path = HOME):
    home.mkdir(parents=True, exist_ok=True)
    data = dict(model, finger=model["finger"].model.model_to_string(),
                tap=model["tap"].model.model_to_string() if model["tap"] else None)
    (home / "model.pkl").write_bytes(pickle.dumps(data))


def load_model(home: Path = HOME) -> dict | None:
    path = home / "model.pkl"
    if not path.exists():
        return None
    import lightgbm as lgb
    data = pickle.loads(path.read_bytes())
    data["finger"] = T.Booster(lgb.Booster(model_str=data["finger"]))
    data["tap"] = T.Booster(lgb.Booster(model_str=data["tap"])) if data["tap"] else None
    return data


def sentences() -> list[str]:
    lines = SENTENCES.read_text().strip().split("\n")
    random.shuffle(lines)
    return lines


def words_right(want: str, got: str) -> float:
    """Share of words right: fewest word edits, as Noboard's research notes count it."""
    a = "".join(c if c.isalpha() or c == "'" else " " for c in want.lower()).split()
    b = "".join(c if c.isalpha() or c == "'" else " " for c in got.lower()).split()
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return max(0.0, 1 - min(d[-1], len(a)) / len(a)) if a else 1.0


# ---------------------------------------------------------------- lessons
class Lesson:
    """One lesson, keyboard or desk. Feed it frames (and key presses in a keyboard lesson).

    Read `prompt`, `note` and `place` to show it. Finished rounds are saved every PER_ROUND sentences.
    """

    def __init__(self, desk: bool, model: dict | None = None, decoder: Decoder | None = None,
                 lines: list[str] | None = None, home: Path = HOME, save=save_round):
        if desk and model is None:
            raise T.TrainingError("Desk lessons need a model: do a keyboard lesson first.")
        self.desk, self.model, self.decoder, self.home, self.save = desk, model, decoder, home, save
        self.lines = lines or sentences()
        self.detector = T.Detector(model, threshold=.01) if model else None
        self.wipe = Wipe(LEFT)
        self.at = self.done = 0
        self.round = None
        self.taps, self.scores, self.saved = [], [], []
        self.note, self.now, self.wiped = "", 0.0, -float("inf")
        self.next_sentence(0.0)

    # what to show
    def next_sentence(self, t):
        self.still = self.done > 0 and self.done % STILL_EVERY == 0 and not getattr(self, "rested", False)
        self.rested = self.still
        self.place, self.typed, self.start = 0, "", t
        self.first_key = self.last_key = 0.0
        if self.still:
            self.prompt = STILL[self.done // STILL_EVERY % len(STILL)]
            self.ends = t + STILL_MS
        else:
            self.prompt = self.lines[self.at % len(self.lines)]
            self.at += 1
            self.ends = float("inf")

    def _new_round(self):
        return {"desk": self.desk, "frames": [], "presses": [], "lines": [], "sentences": 0}

    def _finish(self, t, ok=True):
        r = self.round
        r["lines"].append({"text": self.prompt, "from": self.start, "to": t, "ok": ok})
        if ok:
            r["sentences"] += 1
        self.done += 1
        if r["sentences"] >= PER_ROUND or self.done % PER_ROUND == 0:
            self._save()
        self.next_sentence(t)

    def _save(self):
        r, self.round = self.round, None
        if r and len(r["presses"]) >= 20:
            self.saved.append(self.save(r, self.home))

    def close(self):
        self._save()

    # input
    def key(self, char: str, t: float):
        """A key pressed on the real keyboard (keyboard lessons). char: one letter, ' ', or a name like 'backspace'."""
        if self.desk or self.round is None:
            return
        self.round["presses"].append({"t": t, "char": char if char in BY_CHAR else "unknown"})
        if self.still:
            return
        if char == "backspace":
            self.typed = self.typed[:-1]
        elif char == "enter":
            self._finish(t, ok=len(self.typed) > len(self.prompt) * .5)
            return
        elif char in BY_CHAR:
            self.typed += char
        self.first_key = self.first_key or t
        self.last_key = t

    def frame(self, fr):
        t = self.now = fr["t"]
        if self.round is None:
            self.round = self._new_round()
        self.round["frames"].append(fr)
        if self.detector:
            self.taps += [x for x in self.detector.push(fr) if x["t"] > self.wiped]
        if self.still:
            if t >= self.ends:
                self.taps = []
                self._finish(t)
            return
        if self.desk:
            solid = [x for x in self.taps if x["conf"] > .15 and x["t"] > self.start]
            if self.wipe.push(fr, solid[-1]["t"] if solid else None):
                self.wiped = t
                self._restart(t)
                return
            self.place = T.reached([x for x in self.taps if x["conf"] >= .05 and x["t"] > self.start], self.prompt)
            self._desk_sentence(t)
        elif len(self.typed) > len(self.prompt) * .75 and t - self.last_key > 1500:
            self._read_back()
            self._finish(t)
        elif not self.typed and t - self.start > 7000:
            self.note = "No key yet. Type the sentence on your real keyboard."

    def _read_back(self):
        if self.detector and self.decoder:
            lag = self.detector.lag
            got = self.decoder.decode([x for x in self.taps if self.first_key <= x["t"] - lag <= self.last_key])["text"]
            self.scores.append(words_right(self.prompt, got))
            self.note = f"It read: {got or '(nothing)'}"
        self.taps = []

    def _desk_sentence(self, t):
        solid = [x for x in self.taps if x["conf"] > .15 and x["t"] > self.start]
        if not solid:
            if t - self.start > 6000:
                self.note = "No taps seen yet. Are both hands in the picture?"
            return
        quiet, enough = t - solid[-1]["t"], len(solid) > len(self.prompt) * .5
        if not (enough and quiet > 1200 or quiet > 4000 or t - solid[0]["t"] > 8000 + 500 * len(self.prompt)):
            return
        lag = self.detector.lag
        all_ = [x for x in self.taps if x["t"] > solid[0]["t"] - 100]
        q = T.align([x for x in all_ if x["conf"] >= .03], self.prompt, lag)
        if self.decoder:
            got = self.decoder.decode([x for x in all_ if x["conf"] >= .05])["text"]
            self.scores.append(words_right(self.prompt, got))
        if enough and q["share"] > .6:
            self.round["presses"] += q["presses"]
            self.note = f"Followed {round(100 * q['share'])}% of the letters."
            self.taps = []
            self._finish(t)
        else:
            self._unknown()
            self.taps = []
            self.note = "Could not follow that one, so it does not count. Here is the next."
            self._finish(t, ok=False)

    def _unknown(self):
        lag = self.detector.lag
        self.round["presses"] += [{"t": x["t"] - lag, "char": "unknown"} for x in self.taps if x["conf"] > .15 and x["t"] > self.start]

    def _restart(self, t):
        self._unknown()
        self.round["lines"].append({"text": self.prompt, "from": self.start, "to": t, "ok": False})
        self.taps, self.start, self.place = [], t, 0
        self.note = "Wiped. Type this sentence again."

    def score(self) -> float | None:
        recent = self.scores[-10:]
        return sum(recent) / len(recent) if recent else None
