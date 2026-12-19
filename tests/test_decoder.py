"""The Python reader must read exactly what Noboard's JavaScript reader reads."""
import json
from pathlib import Path

import pytest

from ghost_keys.decoder import Decoder
from ghost_keys.layout import BY_CHAR

CASES = json.loads((Path(__file__).parent / "js_cases.json").read_text())


@pytest.fixture(scope="module")
def decoder():
    return Decoder()


def typed(text):
    out = []
    for i, c in enumerate(text):
        k = BY_CHAR[c]
        out.append({"x": k.x, "y": k.y, "hand": k.hand or "R", "finger": k.finger, "t": i * 115, "conf": .9})
    return out


@pytest.mark.parametrize("raw,expected,context", [
    ("", "", ""), ("c", "C", ""), ("can w", "Can w", ""),
    ("i will meet you tomorow.", "I will meet you tomorrow.", ""),
    ("we went to teh store.", "We went to the store.", ""),
    ("meetme at the station.", "Meet me at the station.", ""),
    ("we'll be there", "We'll be there", ""),
    ("hello, how are you?", "Hello, how are you?", ""),
    ("we should go now. i will drive!", "We should go now. I will drive!", ""),
    ("for dinner", "for dinner", "We went out"),
])
def test_noboard_examples(decoder, raw, expected, context):
    r = decoder.decode(typed(raw), context)
    assert r["text"] == expected and r["raw"] == raw


def test_low_confidence_distractor_and_silence(decoder):
    noisy = typed("see you later")
    b = BY_CHAR["b"]
    noisy.insert(2, {"x": b.x, "y": b.y, "hand": b.hand, "finger": b.finger, "conf": .01, "t": 160})
    assert decoder.decode(noisy)["text"] == "See you later"
    idle = [dict(t, conf=.02) for t in noisy]
    assert decoder.decode(idle) == {"raw": "sebe you later", "text": "", "words": [], "alternatives": []}


def test_same_as_javascript(decoder):
    wrong = []
    for n, c in enumerate(CASES):
        r = decoder.decode(c["taps"], c["context"])
        got = (r["text"], r["raw"], r["alternatives"], [[w["tapFrom"], w["tapTo"]] for w in r["words"]])
        if got != (c["text"], c["raw"], c["alternatives"], c["spans"]):
            wrong.append((n, c["text"], r["text"]))
    assert not wrong, f"{len(wrong)} of {len(CASES)} differ: {wrong[:5]}"
