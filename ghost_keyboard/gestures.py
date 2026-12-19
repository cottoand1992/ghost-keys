"""Whole-hand wipes, the only way Ghost Keyboard presses keys that could do harm (Return, Tab, Command).

Port of Noboard's track/swipe.js (MIT), which only knew the wipe to the left. Here the direction is a parameter:
the whole hand travels fast and straight that way, was calm before, and stops inside the picture. The other hand
has to stay on the desk and keep still, and the wipe starts next to it, so reaching for the mouse is not a wipe.
In Noboard's recordings the wipe to the left never fired in 34 minutes of typing.

Directions are in the picture, typist's view (fingers point up): left (-1, 0), right (1, 0), toward you (0, 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

LEFT, RIGHT, BACK = (-1.0, 0.0), (1.0, 0.0), (0.0, 1.0)


@dataclass
class WipeSettings:            # palm widths and ms, as in Noboard
    far: float = 1.3
    within: float = 420
    level: float = .6
    calm: float = .45
    before: float = 200
    pause: float = 700
    keep: float = 900
    stop: float = 260
    after: float = 15000
    other: float = .5
    near: float = 4


def _centre(p):
    return [(p[0][i] + p[5][i] + p[9][i] + p[17][i]) / 4 for i in (0, 1)]


class Wipe:
    """push(frame, typed_at) -> {'side', 'from'} on the frame where a wipe in `direction` is certain, else None."""

    def __init__(self, direction=LEFT, settings: WipeSettings | None = None):
        self.dir, self.f = direction, settings or WipeSettings()
        self.tracks = {"L": [], "R": []}
        self.last, self.open = -math.inf, None

    def push(self, frame, typed_at=None):
        f, t, hands = self.f, frame["t"], frame["hands"]
        typed_at = t if typed_at is None else typed_at
        if self.open:                                       # the way is done: does the hand stop here?
            o = self.open
            h = next((q for q in hands if q["side"] == o["side"]), None)
            a = self.tracks[o["side"]]
            if not h or len(hands) < 2 or t - o["t"] > f.stop + 240:
                self.open = None
            elif t - o["t"] >= f.stop / 2 and len(a) > 3:
                b = next((q for q in reversed(a) if q["t"] <= t - 90), None)
                e = a[-1]
                if b and math.hypot(e["c"][0] - b["c"][0], e["c"][1] - b["c"][1]) < .35 * e["size"]:
                    self.open = None
                    self.last = t
                    self.tracks["L"].clear(); self.tracks["R"].clear()
                    return {"side": o["side"], "from": o["from"]}
        hit = None
        for h in hands:
            side, p = h["side"], h["p"]
            a = self.tracks[side]
            c = _centre(p)
            size = math.hypot(p[5][0] - p[17][0], p[5][1] - p[17][1])
            if a and t - a[-1]["t"] > 150:
                a.clear()                                   # the hand was away: a new one is not a wipe
            a.append({"t": t, "c": c, "size": size})
            while a[0]["t"] < t - f.keep:
                a.pop(0)
            if self.open or t - self.last < f.pause or t - typed_at > f.after:
                continue
            unit = sorted(q["size"] for q in a)[len(a) >> 1]
            i = len(a) - 2
            while i > 0 and t - a[i]["t"] <= f.within:
                dx, dy = (c[0] - a[i]["c"][0]) / unit, (c[1] - a[i]["c"][1]) / unit
                along = dx * self.dir[0] + dy * self.dir[1]
                across = abs(-dx * self.dir[1] + dy * self.dir[0])
                if along >= f.far and across <= f.level * along:
                    calm = [q for q in a if a[i]["t"] - f.before <= q["t"] <= a[i]["t"]]   # it rested where the wipe began
                    if len(calm) > 1 and t - a[0]["t"] > f.before and all(
                            math.hypot(q["c"][0] - a[i]["c"][0], q["c"][1] - a[i]["c"][1]) < f.calm * unit for q in calm):
                        hit = {"side": side, "from": a[i]["t"]}
                        break
                i -= 1
            if hit:
                break
        if hit:
            b = self.tracks["R" if hit["side"] == "L" else "L"]
            w = [q for q in b if q["t"] >= hit["from"]]
            a0 = next((q for q in self.tracks[hit["side"]] if q["t"] >= hit["from"]), None)
            if len(hands) == 2 and len(w) > 2 and b[0]["t"] <= hit["from"] and a0:
                e = w[-1]
                if (math.hypot(a0["c"][0] - e["c"][0], a0["c"][1] - e["c"][1]) < f.near * e["size"] and a0["size"] > .6 * e["size"]
                        and all(math.hypot(q["c"][0] - e["c"][0], q["c"][1] - e["c"][1]) < f.other * e["size"] for q in w)):
                    self.open = dict(hit, t=t)
        return None
