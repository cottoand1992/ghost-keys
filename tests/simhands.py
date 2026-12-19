"""Pretend hands for tests: two hands above a desk, typing text with ten fingers at 30 frames a second.

Not a model of real hands. It only gives the tap spotter something with the right shape to learn from:
a fingertip that flies to its key, stops on it, and goes back home.
"""
import math
import random

from ghost_keyboard.layout import BY_CHAR

PX = 40                     # pixels per key
ORIGIN = (200, 300)         # pixel position of key Q
HOME = {"L": {1: "f", 2: "d", 3: "s", 4: "a"}, "R": {1: "j", 2: "k", 3: "l", 4: "'"}}


def key_px(kx, ky):
    return ORIGIN[0] + kx * PX, ORIGIN[1] + ky * PX


def hand_points(side, tips, palm_shift):
    """21 MediaPipe points from five fingertip positions (thumb first)."""
    sx, sy = palm_shift
    homes = [key_px(BY_CHAR[HOME[side][f]].x, 1) for f in (1, 2, 3, 4)]
    p = [[0.0, 0.0] for _ in range(21)]
    for f in (1, 2, 3, 4):
        base = 1 + 4 * f
        mcp = (homes[f - 1][0] + sx, homes[f - 1][1] + 110 + sy)
        tip = tips[f]
        for k in range(4):
            q = k / 3
            p[base + k] = [mcp[0] + (tip[0] - mcp[0]) * q, mcp[1] + (tip[1] - mcp[1]) * q]
    mid = sum(h[0] for h in homes) / 4 + sx
    p[0] = [mid, homes[0][1] + 200 + sy]
    for k in range(4):
        q = (k + 1) / 4
        p[1 + k] = [p[0][0] + (tips[0][0] - p[0][0]) * q, p[0][1] + (tips[0][1] - p[0][1]) * q]
    return p


def finger_for(char):
    k = BY_CHAR[char]
    if char == " ":
        return "R", 0
    return k.hand, k.finger


def simulate(text, seed=1, start=0.0):
    """Returns (frames, presses)."""
    rnd = random.Random(seed)
    events, t = [], start + 500
    for c in text:
        if c not in BY_CHAR:
            continue
        t += rnd.uniform(140, 260)
        events.append((t, c))
    end = t + 700
    presses = [{"t": round(e[0], 1), "char": e[1]} for e in events]

    def tip_at(side, f, t):
        if f == 0:
            rest = key_px(5.2 if side == "R" else 3.8, 3.1)
        else:
            k = BY_CHAR[HOME[side][f]]
            rest = key_px(k.x, k.y)
        x, y = rest
        for te, c in events:
            hs, hf = finger_for(c)
            if hs != side or hf != f:
                continue
            k = BY_CHAR[c]
            goal = key_px(k.x, k.y) if f else (rest[0], rest[1] + 6)
            d = t - te
            if -130 <= d <= 0:
                q = 1 - (d / -130) ** 2
            elif 0 < d <= 60:
                q = 1
            elif 60 < d <= 220:
                q = 1 - (d - 60) / 160
            else:
                continue
            x, y = x + (goal[0] - rest[0]) * q, y + (goal[1] - rest[1]) * q
            if -25 <= d <= 15 and f:
                y += 5 * math.cos(d / 25 * math.pi / 2)   # the dip onto the desk
        return x + rnd.gauss(0, .6), y + rnd.gauss(0, .6)

    frames = []
    ft = start
    while ft < end:
        hands = []
        for side in ("L", "R"):
            tips = [tip_at(side, f, ft) for f in range(5)]
            shift = (rnd.gauss(0, .3), rnd.gauss(0, .3))
            hands.append({"side": side, "p": hand_points(side, tips, shift)})
        frames.append({"t": round(ft, 1), "hands": hands})
        ft += 1000 / 30 + rnd.uniform(-2, 2)
    return frames, presses


def wipe(side="L", direction=(-1, 0), seed=1, start=0.0, distance=2.2, typed_before=True):
    """Both hands rest, then one hand slides `distance` palm widths in `direction` in 250 ms and stops."""
    rnd = random.Random(seed)
    frames, presses = simulate("the", seed=seed, start=start) if typed_before else ([], [])
    t = frames[-1]["t"] if frames else start
    rest = {s: [key_px(BY_CHAR[HOME[s][f]].x, 1) if f else key_px(5.2 if s == "R" else 3.8, 3.1) for f in range(5)] for s in ("L", "R")}
    palm = 100.0
    move0, move1, end = t + 600, t + 850, t + 1600
    while t < end:
        t += 1000 / 30
        q = 0 if t < move0 else 1 if t > move1 else (t - move0) / (move1 - move0)
        hands = []
        for s in ("L", "R"):
            sx = sy = 0.0
            if s == side:
                sx, sy = direction[0] * distance * palm * q, direction[1] * distance * palm * q
            tips = [(x + sx + rnd.gauss(0, .5), y + sy + rnd.gauss(0, .5)) for x, y in rest[s]]
            hands.append({"side": s, "p": hand_points(s, tips, (sx, sy))})
        frames.append({"t": round(t, 1), "hands": hands})
    return frames, presses
