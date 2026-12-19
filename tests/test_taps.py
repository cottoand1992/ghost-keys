"""The Python tap spotter must see what Noboard's JavaScript one sees, and the whole chain must read typing."""
import json
from pathlib import Path

import numpy as np
import pytest

from ghost_keyboard import taps as T
from simhands import simulate

HERE = Path(__file__).parent
def test_features_and_map_match_javascript():
    """js_train.json: what Noboard's train() and features() gave for sim_round.json."""
    js = json.loads((HERE / "js_train.json").read_text())
    rounds = json.loads((HERE / "sim_round.json").read_text())
    m = T.train(rounds, trees=5)
    assert (m["unit"], m["lag"], m["thumb"]) == (js["unit"], js["lag"], js["thumb"])
    assert np.allclose(m["map"], js["map"], atol=1e-9)
    tr = T.tracks_of(rounds[0]["frames"], js["unit"], 1500)
    for c in js["feats"]:
        v = T.features(T.window_of(tr[c["s"]], c["i"], js["unit"]), c["f"], c["s"])
        assert np.allclose(v, c["v"], atol=1e-9)


def test_reads_new_typing(model, decoder):
    text = "we should ask him about the keys"
    frames, presses = simulate(text, seed=99, start=10_000)
    det = T.Detector(model)
    found = [tap for fr in frames for tap in det.push(fr)]
    assert abs(len(found) - len(presses)) <= 3
    read = decoder.decode(found)["text"]
    assert read.lower() == text


def test_align_lays_taps_on_sentence(model):
    frames, presses = simulate("see you later", seed=5, start=0)
    det = T.Detector(model)
    found = [tap for fr in frames for tap in det.push(fr)]
    a = T.align(found, "see you later", model["lag"])
    assert a["share"] > .9
