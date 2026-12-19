from ghost_keyboard.gestures import BACK, LEFT, RIGHT, Wipe
from simhands import simulate, wipe


def run(frames, direction):
    w, hits = Wipe(direction), []
    for fr in frames:
        h = w.push(fr, frames[0]["t"])
        if h:
            hits.append(h)
    return hits


def test_each_wipe_fires_once_in_its_own_direction():
    for side, d in [("L", LEFT), ("R", RIGHT), ("L", BACK), ("R", BACK)]:
        frames, _ = wipe(side, d)
        hits = run(frames, d)
        assert len(hits) == 1 and hits[0]["side"] == side, (side, d, hits)
        for other in {LEFT, RIGHT, BACK} - {d}:
            assert run(frames, other) == [], (side, d, other)


def test_typing_is_not_a_wipe():
    frames, _ = simulate("the quick brown fox jumps over the lazy dog " * 3, seed=4)
    for d in (LEFT, RIGHT, BACK):
        assert run(frames, d) == []
