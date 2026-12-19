"""Local English reader: finds the words that explain a run of desk taps best.

A faithful Python port of Noboard's decoder (decoder/index.js and decoder/candidates.js, MIT,
https://github.com/oehlusbert/noboard). english.bin is derived from Tatoeba sentences, CC BY 2.0 FR.

A tap is a dict: t (ms), x, y (key units, Q is 0,0), finger (0 thumb .. 4 little), hand ('L'/'R'), conf (0..1).
decode(taps, context) -> {'text', 'raw', 'words', 'alternatives'}
"""
from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

from .layout import ALPHABET, KEYS, LETTERS, SPACE, distance2, nearest

INF = float("inf")
DATA = Path(__file__).resolve().parent.parent / "data" / "english.bin"


def fold(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def capital(s: str) -> str:
    return s[:1].upper() + s[1:]


class Node:
    __slots__ = ("id", "letter", "children", "word", "mass", "cost")

    def __init__(self, id_: int, letter: int):
        self.id, self.letter, self.children, self.word, self.mass, self.cost = id_, letter, [], 0, 0, 0.0


# ---------------------------------------------------------------- calibration (decoder/calibration.js)
MISSED, OTHER_FINGER, TO_CENTRE = .17, .3, .05


def _profile():
    out = {}
    for k in LETTERS:
        fingers = [0.0] * 10
        hand = 0 if k.hand == "L" else 5
        nxt = [f for f in (k.finger - 1, k.finger + 1) if 0 < f < 5]
        fingers[hand + k.finger] = 1 - OTHER_FINGER
        for f in nxt:
            fingers[hand + f] += OTHER_FINGER / len(nxt)
        r = lambda v: round(v, 3)  # noqa: E731  (JS: +v.toFixed(3))
        out[k.char] = [r(k.x + (4.5 - k.x) * TO_CENTRE), r(k.y + (1 - k.y) * TO_CENTRE), MISSED, *[r(f) for f in fingers]]
    return out


PROFILE = _profile()
OPTIONS = {"bias": 5, "lm": 1, "timing": .65, "sharp": 5, "conf": 1.35, "space": 4.5}


# ---------------------------------------------------------------- model
class Model:
    def __init__(self, path: Path = DATA):
        buf = path.read_bytes()
        end = buf.index(10)
        vocab, n = json.loads(buf[:end].decode())
        self.vocab = vocab
        self.pairs: dict[int, float] = {}
        self.triples: dict[int, float] = {}
        offset = end + 1 + 6 * n
        for a, b, c in struct.iter_unpack("<HHH", buf[end + 1:offset]):
            self.pairs[a * 65536 + b] = math.exp(c / 2048)
        for low, high, c in struct.iter_unpack("<IHH", buf[offset:]):
            self.triples[high * 4294967296 + low] = math.exp(c / 2048)
        root = self.root = Node(0, -1)
        self.ids: dict[str, int] = {}
        serial = 1
        for i in range(1, len(vocab)):
            form, count = vocab[i][0], vocab[i][1]
            token = fold(form)
            self.ids[token] = i
            parent = root
            root.mass += count
            for ch in token:
                letter = ALPHABET[ch]
                nxt = next((c for c in parent.children if c.letter == letter), None)
                if nxt is None:
                    nxt = Node(serial, letter)
                    serial += 1
                    parent.children.append(nxt)
                nxt.mass += count
                parent = nxt
            parent.word = i
        stack = [root]
        while stack:
            p = stack.pop()
            for c in p.children:
                c.cost = math.log(p.mass / c.mass)
                stack.append(c)
        self.proper = [bool(re.match(r"^[A-HJ-Z]|^I[a-z]", v[0])) for v in vocab]


# ---------------------------------------------------------------- strokes path (index.js)
def _observations(taps):
    spread = 0.0
    residuals = []
    for tap in taps:
        hand, finger = tap.get("hand"), tap.get("finger")
        if finger == 0 or not hand:
            residuals.append(None)
            continue
        best, low = None, 1.15
        for k in KEYS:
            if hand != k.hand:
                continue
            d = distance2(tap["x"], tap["y"], k) + (0 if finger is None or k.finger == finger else .46)
            if d < low:
                low, best = d, k
        spread += min(low, .8)
        residuals.append(best and {"hand": hand, "x": tap["x"] - best.x, "y": tap["y"] - best.y,
                                   "weight": tap.get("conf", .8) if tap.get("conf") is not None else .8})
    sharpness = max(2.35, min(7, 1.36 / (spread / len(taps) + .065)))
    out = []
    n = len(taps)
    for i, tap in enumerate(taps):
        dx = dy = 0.0
        total = 2.0
        for j in range(max(0, i - 24), min(i + 24, n - 1) + 1):
            r = residuals[j]
            if not r or r["hand"] != tap.get("hand"):
                continue
            w = r["weight"] * (1 - abs(i - j) / 25)
            dx += r["x"] * w
            dy += r["y"] * w
            total += w
        x, y = tap["x"] - dx / total, tap["y"] - dy / total
        conf = tap.get("conf") if tap.get("conf") is not None else .8
        th, tf = tap.get("hand"), tap.get("finger")

        def cost(k, x=x, y=y, conf=conf, th=th, tf=tf):
            d = distance2(x, y, k)
            hand = 2.2 if th and k.hand and th != k.hand else 0
            finger = 0 if tf is None or tf == k.finger else (2.5 if tf == 0 or k is SPACE else 1.65)
            return (d * sharpness + hand + finger) * (.6 + .4 * conf)

        mark = nearest(x, y)
        out.append({"costs": [cost(k) for k in LETTERS], "space": cost(SPACE), "skip": 3 + 5 * conf,
                    "mark": mark.char, "markCost": cost(mark)})
    return out


class _Frontier:
    __slots__ = ("states", "limit")

    def __init__(self):
        self.states, self.limit = {}, INF

    def add(self, node, prev, cost, history, start):
        if cost > self.limit:
            return
        self.limit = min(self.limit, cost + 11)
        key = node.id * 65536 + prev
        old = self.states.get(key)
        if old is None or old[2] > cost:
            self.states[key] = (node, prev, cost, history, start)

    def best(self):
        lst = [s for s in self.states.values() if s[2] <= self.limit]
        lst.sort(key=lambda s: s[2])
        return lst[:48]


def _decode_strokes(model: Model, taps, initial, raw):
    root, vocab, pairs = model.root, model.vocab, model.pairs
    obs = _observations(taps)
    n = len(taps)
    beams = [_Frontier() for _ in range(n + 2)]
    beams[0].add(root, initial, 0, None, 0)
    finals = []

    def literal(s, i):
        node, cost = root, s[2]
        for j in range(i, len(raw)):
            ch = raw[j]
            if not re.match(r"[a-z']", ch):
                break
            if ch != "'":
                node = next((c for c in node.children if c.letter == ALPHABET[ch]), None) if node else None
                cost += obs[j]["costs"][ALPHABET[ch]]
            end = j + 1
            sep = raw[end] if end < len(raw) else ""
            if sep and not re.match(r"[ ,.?!]", sep):
                continue
            value = raw[i:end]
            prefix = (not sep) and node is not None and (not node.word or len(node.children) > 0)
            if not prefix and ((node is not None and node.word) or cost - s[2] > len(value) * .42):
                break
            penalty = math.log(root.mass / node.mass) + .8 if prefix else 13 + len(value) * 1.1
            item = {"value": value, "from": i, "to": end, "cost": cost + penalty, "last": s[3],
                    "mark": sep if sep and sep != " " else ""}
            if not sep:
                finals.append(item)
            else:
                beams[end + 1].add(root, 0 if re.match(r"[.!?]", sep) else -1, item["cost"] + obs[end]["markCost"], item, end + 1)
            break

    def finish(node, prev):
        wid = node.word
        prior = vocab[wid][1] / root.mass
        pair = pairs.get(prev * 65536 + wid, 0)
        count = vocab[prev][1] if 0 <= prev < len(vocab) else 0
        prob = pair / (count + 80) + prior * (.14 + 80 / (count + 80))
        return -math.log(prob * root.mass / node.mass)

    for i in range(n + 1):
        o = obs[i] if i < n else None
        after = obs[i + 1] if i + 1 < n else None
        nxt = beams[i + 1]
        later = beams[i + 2] if i + 2 < len(beams) else None
        active = beams[i].best()
        beams[i] = None
        fresh = next((s for s in active if s[0] is root), None)
        if fresh and o and (not i or fresh[3]):
            literal(fresh, i)

        def close(s, nd, cost, i=i, o=o, nxt=nxt):
            wid = nd.word
            if not wid:
                return
            cost += finish(nd, s[1])
            item = {"id": wid, "from": s[4], "to": i, "cost": cost, "last": s[3], "mark": ""}
            if not o:
                finals.append(item)
                return
            if o["space"] < 10:
                nxt.add(root, wid, cost + o["space"], item, i + 1)
            if o["mark"] in ",.?!":
                punct = dict(item, mark=o["mark"])
                nxt.add(root, wid if o["mark"] == "," else 0, cost + o["markCost"], punct, i + 1)
            if o["space"] > 1:
                gap = taps[i]["t"] - taps[i - 1]["t"] if i > 0 else float("nan")
                split = 1.6 if gap > 220 else 3.1
                for child in root.children:
                    d = o["costs"][child.letter]
                    if d < 9:
                        nxt.add(child, wid, cost + split + child.cost + d, item, i)

        for s in active:
            node, prev, cost, history, start = s
            if node is not root:
                close(s, node, cost)
                if o and (o["space"] < 6 or o["mark"] in ",.?!"):
                    for a in node.children:
                        if a.word:
                            close(s, a, cost + a.cost + 5)
            elif not o and history:
                finals.append(dict(history, cost=cost))
            if not o:
                continue
            skip = .4 if o["mark"] == "'" else (.6 if node is root and history and o["space"] < 2 else o["skip"])
            nxt.add(node, prev, cost + skip, history, i + 1 if node is root else start)
            for a in node.children:
                ac = cost + a.cost
                d = o["costs"][a.letter]
                if d < 13:
                    nxt.add(a, prev, ac + d, history, start)
                swap = after["costs"][a.letter] if after else INF
                for b in a.children:
                    e = o["costs"][b.letter]
                    if e > 9:
                        continue
                    nxt.add(b, prev, ac + b.cost + 5 + e, history, start)
                    if swap < 9 and swap < d:
                        later.add(b, prev, ac + b.cost + 3.4 + e + swap, history, start)
    return finals


# ---------------------------------------------------------------- detector-candidates path (candidates.js)
def _observe(tap, table, opt):
    conf = tap.get("conf") if tap.get("conf") is not None else .8
    p = min(.98, max(.005, conf))
    odds = math.log(p / (1 - p))
    finger_ = tap.get("finger")
    thumb = finger_ == 0 or (finger_ is None and tap["y"] > 2.5)
    hand = tap.get("hand")
    costs = []
    for row in table:
        d = (tap["x"] - row[0]) ** 2 + (tap["y"] - row[1]) ** 2
        f = row[3 + finger_ + (5 if hand == "R" else 0)] if hand and finger_ is not None else 1
        density = math.exp(-opt["sharp"] * d) * (.2 + .8 * f) + .04 * math.exp(-d)
        costs.append(-math.log((1 - row[2]) * density) - opt["bias"] - opt["conf"] * min(odds, 1.5))
    return {"thumb": thumb, "costs": costs, "best": min(costs), "space": -opt["space"] - opt["conf"] * odds, "t": tap["t"]}


def _interval(dt, mean, width, missed):
    z = (dt - mean - 155 * missed) / math.sqrt(width * width + 4600 * missed)
    return min(14 if z < 0 else 4.5, .5 * z * z) + .32 * missed


def _language(model, node, prev, before):
    vocab, root, pairs, triples = model.vocab, model.root, model.pairs, model.triples
    wid = node.word
    uni = vocab[wid][1] / root.mass
    count = vocab[prev][1] if 0 <= prev < len(vocab) else 0
    pair = pairs.get(prev * 65536 + wid, 0)
    prob = .07 * uni + (pair + 25 * uni) / (count + 25)
    if pair and before >= 0:
        prefix = before * 65536 + prev
        tri = triples.get(prefix * 65536 + wid)
        if tri:
            prob += .65 * tri / (60 + pairs.get(prefix, 0))
    return (math.log(node.mass / vocab[wid][1]) - (.4 if prev == 0 else 1) * math.log(prob / uni)
            + (2 if model.proper[wid] else 0))


def _search(model, taps, initial, calibration, opt):
    root = model.root
    lm, timing = opt["lm"], opt["timing"]
    table = [calibration[k.char] for k in LETTERS]
    miss = [-math.log(row[2]) for row in table]
    obs = [_observe(t, table, opt) for t in taps]
    # state: [node, prev, cost, history, start, last]
    active = [[root, initial, 0.0, None, 0, -1]]
    finals = []
    for i in range(len(obs) + 1):
        o = obs[i] if i < len(obs) else None
        states: dict[int, list] = {}
        starts = [a for a in root.children if o["costs"][a.letter] < 1] if o and not o["thumb"] else []
        lim = [INF]

        def add(node, prev, cost, history, start, last):
            if cost > lim[0]:
                return
            lim[0] = min(lim[0], cost + 7)
            key = node.id * 65536 + prev
            old = states.get(key)
            if old is None or old[2] > cost:
                if old is not None and old[3] is history:
                    cost -= math.log1p(math.exp(cost - old[2]))
                states[key] = [node, prev, cost, history, start, last]
            elif old[3] is history:
                old[2] -= math.log1p(math.exp(old[2] - cost))

        roots = 0
        for s in active:
            node, prev, cost, history, start, last = s
            gap = 0 if last < 0 or not o else ((o["t"] - obs[last]["t"]) or 155)
            fresh = node is root
            if fresh:
                roots += 1
                if roots > 3:
                    continue
            if o:
                add(node, prev, cost, history, i + 1 if fresh else start, last)
            elif fresh and history:
                finals.append(dict(history, cost=cost))
            if not fresh and (not o or o["thumb"] or gap >= 180):
                hl = history["last"] if history else None
                before = hl["id"] if hl and hl.get("id") is not None else (initial if history else -1)

                def close(nd, score, lost, prev=prev, start=start, history=history, gap=gap, o=o, before=before, i=i):
                    if not nd.word:
                        return
                    score += lm * _language(model, nd, prev, before)
                    if score > lim[0] + 7:
                        return
                    item = {"id": nd.word, "from": start, "to": i, "cost": score, "last": history, "mark": ""}
                    if not o:
                        finals.append(item)
                    elif o["thumb"]:
                        add(root, nd.word, score + o["space"] + timing * _interval(gap, 110, 52, lost), item, i + 1, i)
                    else:
                        split = score + 3 + timing * _interval(gap, 340, 110, lost)
                        for a in starts:
                            add(a, nd.word, split + lm * a.cost + o["costs"][a.letter], item, i, i)

                close(node, cost, 0)
                if not o or gap > 120:
                    for a in node.children:
                        ca = cost + lm * a.cost + miss[a.letter]
                        close(a, ca, 1)
                        if gap > 260 and o["thumb"]:
                            for b in a.children:
                                close(b, ca + lm * b.cost + miss[b.letter], 2)
            if not o or o["thumb"] or o["best"] > 2:
                continue
            same_hand = last >= 0 and taps[last].get("hand") == taps[i].get("hand")
            same_finger = same_hand and taps[last].get("finger") == taps[i].get("finger")
            mean = 235 if fresh else 219 if same_finger else (195 if taps[i].get("hand") == "R" else 150) if same_hand else 122
            width = 108 if fresh else 71 if same_hand else 63
            direct = 0 if last < 0 else timing * _interval(gap, mean, width, 0)
            one = 0 if last < 0 else timing * _interval(gap, 235 if fresh else 145, width, 1)
            two = INF if gap < 275 else timing * _interval(gap, 235 if fresh else 145, width, 2)
            for a in node.children:
                ca = cost + lm * a.cost
                d = o["costs"][a.letter]
                if d < 2:
                    add(a, prev, ca + d + direct, history, start, i)
                if ca + one + o["best"] + miss[a.letter] > lim[0]:
                    continue
                lost = ca + miss[a.letter]
                for b in a.children:
                    cb = lost + lm * b.cost
                    e = o["costs"][b.letter]
                    if e < 2:
                        add(b, prev, cb + e + one, history, start, i)
                    if cb + two + o["best"] + miss[b.letter] > lim[0]:
                        continue
                    for c in b.children:
                        f = o["costs"][c.letter]
                        if f < 1:
                            add(c, prev, cb + miss[b.letter] + lm * c.cost + f + two, history, start, i)
        active = [s for s in states.values() if s[2] <= lim[0]]
        active.sort(key=lambda s: s[2])
        del active[48:]
    return finals


# ---------------------------------------------------------------- results
def _render_results(finals, raw, vocab, beginning):
    def render(tail):
        items = []
        w = tail
        while w:
            items.append(w)
            w = w["last"]
        items.reverse()
        cap = beginning
        words = []
        for w in items:
            original = raw[w["from"]:w["to"]]
            text = w["value"] if w.get("value") is not None else vocab[w["id"]][0]
            if w.get("value") is None and "'" in original and len(vocab[w["id"]]) > 2 and vocab[w["id"]][2]:
                text = vocab[w["id"]][2]
            if cap:
                text = capital(text)
            cap = bool(re.search(r"[.!?]", w["mark"]))
            last_cost = w["last"]["cost"] if w["last"] else 0
            words.append({"raw": original, "text": text, "tapFrom": w["from"], "tapTo": w["to"],
                          "corrected": original.lower() != text.lower(), "score": (last_cost or 0) - w["cost"]})
        return {"words": words, "text": " ".join(wd["text"] + items[k]["mark"] for k, wd in enumerate(words))}

    finals.sort(key=lambda f: f["cost"])
    result = render(finals[0] if finals else None)
    alternatives = []
    for f in finals[1:20]:
        t = render(f)["text"]
        if t != result["text"] and t not in alternatives:
            alternatives.append(t)
        if len(alternatives) == 3:
            break
    return {**result, "raw": raw, "alternatives": alternatives}


class Decoder:
    def __init__(self, path: Path = DATA, profile=PROFILE, options=OPTIONS):
        self.model, self.profile, self.options = Model(path), profile, options

    def decode(self, taps: list[dict], context: str = "") -> dict:
        if not taps:
            return {"text": "", "raw": "", "words": [], "alternatives": []}
        model = self.model
        raw = "".join(nearest(t["x"], t["y"]).char for t in taps)
        beginning = not context.strip() or bool(re.search(r"[.!?]\s*$", context))
        initial = 0 if beginning else model.ids.get(fold(context.strip().split()[-1]), -1)
        if any(t.get("conf") is not None and t["conf"] < .2 for t in taps):
            confidence = sum(t["conf"] if t.get("conf") is not None else .8 for t in taps)
            duration = (taps[-1]["t"] - taps[0]["t"]) / 1000
            if confidence < .2 * len(taps) or (confidence < .4 * len(taps) and confidence < duration):
                return {"text": "", "raw": raw, "words": [], "alternatives": []}
            return _render_results(_search(model, taps, initial, self.profile, self.options), raw, model.vocab, beginning)
        return _render_results(_decode_strokes(model, taps, initial, raw), raw, model.vocab, beginning)
