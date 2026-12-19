"""Tap spotter: learns what a tap looks like for one person and one camera, from typing on a real keyboard.

Python port of Noboard's track/learn.js (MIT, https://github.com/oehlusbert/noboard). Same features: each fingertip
200 ms back and 167 ms ahead, relative to the palm and the other fingers. The boosted trees are LightGBM here.

A frame is {'t': ms, 'hands': [{'side': 'L'|'R', 'p': [[x, y]] * 21}]} in pixels, typist's view (fingers point up),
in MediaPipe's 21-point hand order. Presses are [{'t': ms, 'char': 'a'}] from the real keyboard.
"""
from __future__ import annotations

import math
from bisect import bisect_right

import numpy as np

from .layout import BY_CHAR

TIP = [4, 8, 12, 16, 20]
STEP, PAST, FUTURE = 1000 / 30, 6, 5
W = PAST + FUTURE + 1
END = FUTURE * STEP
SIDES = ("L", "R")


def median(values) -> float:
    s = sorted(values)
    return s[len(s) >> 1]


def ridge(X, Y, penalty) -> np.ndarray:
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    return np.linalg.solve(X.T @ X + np.diag(penalty), X.T @ Y)


def palm_of(p):
    return [(p[0][a] + p[5][a] + p[9][a] + p[13][a] + p[17][a]) / 5 for a in (0, 1)]


class Follower:
    """The keyboard follows the palm: slowly while typing, quickly once the hand has clearly moved elsewhere."""

    def __init__(self, unit: float, follow: float):
        self.unit, self.follow, self.at, self.last, self.away = unit, follow, None, None, 0.0
        self.to, self.rehome_from, self.recent = None, None, []

    def rehome(self):
        """After a gesture the hand comes back to the keys: jump to where it settles, instead of creeping there."""
        self.rehome_from = self.to

    def __call__(self, p, t):
        to = palm_of(p)
        self.to = to
        if self.rehome_from is not None:          # Ghost Keyboard addition, not in Noboard
            self.recent = [(q, r) for q, r in self.recent if q > t - 150] + [(t, to)]
            gone = math.hypot(to[0] - self.rehome_from[0], to[1] - self.rehome_from[1]) > self.unit
            calm = len(self.recent) > 3 and all(math.hypot(r[0] - to[0], r[1] - to[1]) < .15 * self.unit for _, r in self.recent)
            if gone and calm:
                self.at, self.rehome_from, self.recent, self.away = to, None, [], 0.0
        dt = min(100, t - (self.last if self.last is not None else t))
        self.last = t
        if self.at is None:
            self.at = to
        self.away = self.away + dt if math.hypot(to[0] - self.at[0], to[1] - self.at[1]) > 1.5 * self.unit else 0
        k = 1 - math.exp(-dt / (120 if self.away > 200 else self.follow))
        self.at = [v + (to[i] - v) * k for i, v in enumerate(self.at)]
        return self.at


def covered(track, i) -> bool:
    """No long hole where the hand was lost, around frame i."""
    t = track[i]["t"]
    if track[0]["t"] > t - PAST * STEP - 20 or track[-1]["t"] < t + END - 20:
        return False
    j = i
    while j > 0 and track[j]["t"] > t - PAST * STEP:
        if track[j]["t"] - track[j - 1]["t"] > 110:
            return False
        j -= 1
    j = i
    while j < len(track) - 1 and track[j]["t"] < t + END:
        if track[j + 1]["t"] - track[j]["t"] > 110:
            return False
        j += 1
    return True


def _point(p, k, ax):
    if k > 5:
        return p[TIP[k - 6] - 2][ax]
    if k < 5:
        return p[TIP[k]][ax]
    return (p[5][ax] + p[9][ax] + p[13][ax] + p[17][ax]) / 4


def window_of(track, i, unit):
    """Evenly spaced in time around frame i: five tips, the palm, then the middle joint of each finger."""
    t0 = track[i]["t"]
    j = i
    while j > 0 and track[j]["t"] > t0 - PAST * STEP:
        j -= 1
    idx = []
    n = len(track)
    for w in range(W):
        t = t0 + (w - PAST) * STEP
        while j < n - 2 and track[j + 1]["t"] < t:
            j += 1
        a = track[j]
        if j + 1 < n:
            b = track[j + 1]
            f = max(0.0, min(1.0, (t - a["t"]) / (b["t"] - a["t"])))
        else:
            b, f = a, 0.0
        idx.append((a, b, f))
    X = np.array([[(_point(a["p"], k, 0) * (1 - f) + _point(b["p"], k, 0) * f) / unit for a, b, f in idx] for k in range(11)])
    Y = np.array([[(_point(a["p"], k, 1) * (1 - f) + _point(b["p"], k, 1) * f) / unit for a, b, f in idx] for k in range(11)])
    speed = np.hypot(np.diff(X, axis=1), np.diff(Y, axis=1))
    home = [v / unit for v in track[i]["home"]]
    return X, Y, speed, home


def features(win, f, side) -> list[float]:
    X, Y, speed, home = win
    c = PAST
    others = [k for k in (1, 2, 3, 4) if k != f]
    out = [f, 0 if side == "L" else 1]
    for w in range(W):
        if w != c:
            out += [X[f][w] - X[f][c], Y[f][w] - Y[f][c],
                    X[f][w] - X[5][w] - X[f][c] + X[5][c], Y[f][w] - Y[5][w] - Y[f][c] + Y[5][c]]
    for w in range(W - 1):
        o = [speed[k][w] for k in others]
        out += [speed[f][w], (o[0] + o[1] + o[2] + (o[3] if len(o) > 3 else 0)) / len(o), max(o), min(o), speed[5][w]]
    j = f + 6
    for w in range(1, W):
        out += [X[f][w] - X[j][w] - X[f][c] + X[j][c], Y[f][w] - Y[j][w] - Y[f][c] + Y[j][c]]
    out += [X[f][c] - X[j][c], Y[f][c] - Y[j][c]]
    for nb in (f - 1, f + 1):
        out += [X[f][c] - X[nb][c], Y[f][c] - Y[nb][c]] if 0 <= nb < 5 else [0, 0]
    out += [X[f][c] - home[0], Y[f][c] - home[1], X[f][c] - X[5][c], Y[f][c] - Y[5][c]]
    return [float(v) for v in out]


def basis(x, y, s, f):
    """Fingertip relative to the followed palm -> key units: smooth map plus an offset per finger."""
    L = 1 if s == "L" else 0
    u, v = x / 4, y / 4
    hand = [1, u, v, u * v, u * u, v * v]
    return [q * L for q in hand] + [q * (1 - L) for q in hand] + [1 if h == s and k == f else 0 for h in SIDES for k in (1, 2, 3, 4)]


PENALTY = [1e-3, 1e-2, 1e-2, .5, .5, .5] * 2 + [1] * 8


def place(M, b):
    return [float(sum(v * M[i][c] for i, v in enumerate(b))) for c in (0, 1)]


def relative(fr, f, unit):
    return [(fr["p"][TIP[f]][0] - fr["home"][0]) / unit, (fr["p"][TIP[f]][1] - fr["home"][1]) / unit]


def tracks_of(frames, unit, follow):
    out = {}
    for s in SIDES:
        go = Follower(unit, follow)
        out[s] = [{"t": fr["t"], "p": h["p"], "home": go(h["p"], fr["t"])} for fr in frames for h in fr["hands"] if h["side"] == s]
    return out


def nearest_frame(track, t) -> int:
    lo, hi = 0, len(track) - 1
    while hi - lo > 1:
        m = (lo + hi) >> 1
        if track[m]["t"] <= t:
            lo = m
        else:
            hi = m
    return lo if t - track[lo]["t"] < track[hi]["t"] - t else hi


# ---------------------------------------------------------------- boosted trees
class Booster:
    """Yes/no trees (LightGBM). `score(rows)` gives the chance of a tap per row."""

    def __init__(self, model):
        self.model = model

    @classmethod
    def train(cls, X, y, w, trees=500):
        import lightgbm as lgb
        params = dict(objective="binary", learning_rate=.07, num_leaves=31, max_depth=5, lambda_l2=5,
                      min_sum_hessian_in_leaf=2, feature_fraction=.25, max_bin=32, verbose=-1, seed=1, num_threads=0)
        return cls(lgb.train(params, lgb.Dataset(np.asarray(X), np.asarray(y), weight=np.asarray(w, float)), trees))

    def score(self, rows) -> np.ndarray:
        return self.model.predict(np.asarray(rows, float))


class TrainingError(Exception):
    pass


def train(rounds, size=None, follow=1500, trees=500) -> dict:
    """rounds: [{'frames': [...], 'presses': [{'t', 'char'}]}] -> tap model."""
    spans = [math.hypot(h["p"][5][0] - h["p"][17][0], h["p"][5][1] - h["p"][17][1]) for r in rounds for fr in r["frames"] for h in fr["hands"]]
    if not spans:
        raise TrainingError("No hands were visible while teaching.")
    unit = median(spans) / 2.6
    R = [dict(r, tracks=tracks_of(r["frames"], unit, follow)) for r in rounds]
    R = [r for r in R if len(r["tracks"]["L"]) > 50 and len(r["tracks"]["R"]) > 50]
    if not R:
        raise TrainingError("Both hands must be visible while teaching.")

    def speed_at(tr, t, f):
        i = nearest_frame(tr, t)
        if not i:
            return 0
        return math.hypot(tr[i]["p"][TIP[f]][0] - tr[i - 1]["p"][TIP[f]][0], tr[i]["p"][TIP[f]][1] - tr[i - 1]["p"][TIP[f]][1]) / unit

    presses = [(r, p, BY_CHAR[p["char"]]) for r in R for p in r["presses"] if p["char"] in BY_CHAR]
    # Camera delay: a finger flies to the key and stops. Take the shift with the sharpest stop.
    lag, best = 0, -math.inf
    for l in range(-20, 251, 10):
        m = sum(min(1, speed_at(r["tracks"][k.hand], p["t"] + l - 70, k.finger)) - min(1, speed_at(r["tracks"][k.hand], p["t"] + l + 15, k.finger))
                for r, p, k in presses if k.finger)
        if m > best:
            best, lag = m, l
    # Space: the thumb that moves before the press.
    move = {s: sum(min(1, speed_at(r["tracks"][s], p["t"] + lag - 60, 0)) for r, p, k in presses if not k.finger) for s in SIDES}
    thumb = "L" if move["L"] > move["R"] else "R"
    taps = []
    for r, p, key in presses:
        t = p["t"] + lag
        s = key.hand if key.finger else thumb
        i = nearest_frame(r["tracks"][s], t)
        if abs(r["tracks"][s][i]["t"] - t) < 40:
            taps.append({"r": r, "t": t, "key": key, "s": s, "f": key.finger})
    letters = [p for p in taps if p["f"]]
    if len(letters) < 60:
        raise TrainingError("Too few key presses with the hands in view.")

    def tip_at(p, s, f):
        tr = p["r"]["tracks"][s]
        return relative(tr[nearest_frame(tr, p["t"])], f, unit)

    # Nobody types by the book: alternate between the map and which finger was really on the key.
    M = None
    for rnd in range(4):
        M = ridge([basis(*tip_at(p, p["s"], p["f"]), p["s"], p["f"]) for p in letters], [[p["key"].x, p["key"].y] for p in letters], PENALTY)
        if rnd < 3:
            for p in letters:
                low = math.inf
                for s in SIDES:
                    for f in (1, 2, 3, 4):
                        x, y = place(M, basis(*tip_at(p, s, f), s, f))
                        c = math.hypot(x - p["key"].x, y - p["key"].y) + (0 if s == p["key"].hand and f == p["key"].finger else .6)
                        if c < low:
                            low, p["s"], p["f"] = c, s, f

    X = {"finger": [], "thumb": []}; Yv = {"finger": [], "thumb": []}; Wt = {"finger": [], "thumb": []}
    for r in R:
        other = sorted(p["t"] + lag for p in r["presses"] if p["char"] not in BY_CHAR)   # backspace, shift: finger unknown
        for s in SIDES:
            tr = r["tracks"][s]
            mine = [sorted(p["t"] for p in taps if p["r"] is r and p["s"] == s and p["f"] == f) for f in range(5)]
            for i in range(len(tr)):
                ti = tr[i]["t"]
                if not covered(tr, i) or _near(other, ti) < 90:
                    continue
                win = None
                for f in range(5):
                    if not f and s != thumb:
                        continue
                    near = _near(mine[f], ti)
                    yes = near <= 17
                    if not yes and near <= 50:
                        continue                            # the edge of a tap is neither yes nor no
                    keep = 4 if f else 2
                    if not yes and (i + f) % keep:
                        continue                            # plenty of "no": keep a share and weigh it up
                    if win is None:
                        win = window_of(tr, i, unit)
                    g = "finger" if f else "thumb"
                    X[g].append(features(win, f, s)); Yv[g].append(1 if yes else 0); Wt[g].append(1 if yes else keep)
    err = [math.hypot(*(np.array(place(M, basis(*tip_at(p, p["s"], p["f"]), p["s"], p["f"]))) - [p["key"].x, p["key"].y])) for p in letters]
    draw = {}
    for s in SIDES:
        q = [p for p in letters if p["s"] == s]
        draw[s] = ridge([[p["key"].x - 4.5, p["key"].y - 1, 1] for p in q], [[v * unit for v in tip_at(p, p["s"], p["f"])] for p in q], [.1, .1, 1e-6])
    return {"version": 4, "size": size, "unit": unit, "lag": lag, "follow": follow, "thumb": thumb, "map": M, "draw": draw,
            "presses": len(taps), "error": median(err),
            "finger": Booster.train(X["finger"], Yv["finger"], Wt["finger"], trees),
            "tap": Booster.train(X["thumb"], Yv["thumb"], Wt["thumb"], trees) if any(Yv["thumb"]) else None}


def _near(sorted_times, t) -> float:
    if not sorted_times:
        return math.inf
    k = bisect_right(sorted_times, t)
    return min(abs(sorted_times[j] - t) for j in (k - 1, k) if 0 <= j < len(sorted_times))


# ---------------------------------------------------------------- live detection
class Detector:
    """Push frames as they come; get back the taps that are final. Each tap: t, x, y (key units), finger, hand, conf."""

    def __init__(self, model, threshold=.05, same_finger=85, other=45):
        self.m, self.threshold, self.same_finger, self.other = model, threshold, same_finger, other
        self.tracks = {"L": [], "R": []}
        self.go = {s: Follower(model["unit"], model["follow"]) for s in SIDES}
        self.seen = {"L": -math.inf, "R": -math.inf}
        self.pool, self.done = [], -math.inf
        self.lag = model["lag"]

    def push(self, frame) -> list[dict]:
        m, unit, t_now = self.m, self.m["unit"], frame["t"]
        for h in frame["hands"]:
            self.seen[h["side"]] = t_now
        typing = t_now - min(self.seen.values()) < 400          # one hand away at the mouse: nobody is typing
        for h in frame["hands"]:
            side, a = h["side"], self.tracks[h["side"]]
            a.append({"t": t_now, "p": h["p"], "home": self.go[side](h["p"], t_now)})
            while a[0]["t"] < t_now - 900:
                a.pop(0)
            i = next((k for k in range(len(a) - 1, -1, -1) if a[k]["t"] <= t_now - END + 5), -1)
            if i < 0 or a[i].get("scored") or not covered(a, i):
                continue
            a[i]["scored"] = True
            if not typing:
                continue
            win = window_of(a, i, unit)
            fingers = [f for f in range(1, 5)]
            confs = dict(zip(fingers, m["finger"].score([features(win, f, side) for f in fingers])))
            if side == m["thumb"] and m["tap"] is not None:
                confs[0] = float(m["tap"].score([features(win, 0, side)])[0])
            for f, conf in sorted(confs.items()):
                if conf < self.threshold:
                    continue
                x, y = place(m["map"], basis(*relative(a[i], f, unit), side, f)) if f else (4.5, 3)
                self.pool.append({"t": a[i]["t"], "x": x, "y": y, "finger": f, "hand": side, "conf": float(conf)})
        # A tap is final once nothing stronger can still arrive next to it.
        settled = t_now - END - self.same_finger

        def clash(p, q):
            return abs(p["t"] - q["t"]) < (self.same_finger if p["hand"] == q["hand"] and p["finger"] == q["finger"] else self.other)

        out = [p for p in self.pool if self.done < p["t"] <= settled
               and not any(q is not p and q["conf"] > p["conf"] and clash(p, q) for q in self.pool)]
        self.pool = [p for p in self.pool if p["t"] > settled - 2 * self.same_finger]
        self.done = settled
        return sorted(out, key=lambda p: p["t"])


# ---------------------------------------------------------------- desk lessons
def _cost(a, c):
    k = BY_CHAR[c]
    if (not a["finger"]) != (not k.finger):
        return 9
    return min(7, ((a["x"] - k.x) ** 2 + (a["y"] - k.y) ** 2) / .35) - a["conf"] if a["finger"] else -a["conf"]


def align(taps, text, lag):
    """On the bare desk the sentence is known: lay the taps along it. Returns presses and the share matched."""
    chars = [c for c in text.lower() if c in BY_CHAR]
    n, m = len(taps), len(chars)
    D = np.zeros((n + 1, m + 1)); src = np.zeros((n + 1, m + 1), np.uint8)
    for i in range(n + 1):
        for j in range(m + 1):
            if not (i or j):
                continue
            skip = D[i - 1][j] + .3 + 2.5 * taps[i - 1]["conf"] if i else math.inf
            miss = D[i][j - 1] + 2.5 if j else math.inf
            hit = D[i - 1][j - 1] + _cost(taps[i - 1], chars[j - 1]) if i and j else math.inf
            D[i][j] = min(skip, miss, hit)
            src[i][j] = 0 if D[i][j] == hit else 1 if D[i][j] == skip else 2
    presses, missed = [], []
    i, j = n, m
    while i or j:
        if src[i][j] == 0 and i and j:
            presses.insert(0, {"t": taps[i - 1]["t"] - lag, "char": chars[j - 1]}); i -= 1; j -= 1
        elif src[i][j] == 1 and i:
            i -= 1
        else:
            missed.insert(0, taps[i - 1]["t"] - lag + 90 if i else (taps[0]["t"] - lag if taps else 0)); j -= 1
    allp = presses + [{"t": t, "char": "unknown"} for t in missed]
    return {"share": len(presses) / m if m else 0, "presses": sorted(allp, key=lambda p: p["t"])}


def reached(taps, text) -> int:
    """While a desk sentence is typed: how many of its characters are done (for the marker). Same costs as align."""
    at = [(c, i) for i, c in enumerate(text.lower()) if c in BY_CHAR]
    m = len(at)
    if not taps or not m:
        return 0
    row = [j * 2.5 for j in range(m + 1)]
    for a in taps:
        nxt = [0.0] * (m + 1)
        nxt[0] = row[0] + .3 + 2.5 * a["conf"]
        for j in range(1, m + 1):
            nxt[j] = min(row[j] + .3 + 2.5 * a["conf"], nxt[j - 1] + 2.5, row[j - 1] + _cost(a, at[j - 1][0]))
        row = nxt
    best = 0
    for j in range(1, m + 1):
        if row[j] < row[best]:
            best = j
    return at[best - 1][1] + 1 if best else 0
