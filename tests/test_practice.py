"""Lessons on pretend hands: keyboard lesson -> fit -> desk lesson -> fit again."""
from ghost_keyboard import practice as P
from simhands import simulate, wipe
from ghost_keyboard.gestures import RIGHT

LINES = ["we should ask him about the keys", "she bought a new car last week", "where did you put the keys",
         "tom wants to learn how to swim", "my brother works in a bank", "i think we should go home now"]


def test_words_right():
    assert P.words_right("we went home", "We went home.") == 1
    assert abs(P.words_right("we went home", "we want home") - 2 / 3) < 1e-9
    assert P.words_right("a b", "") == 0


def test_keyboard_then_desk(tmp_path, model, decoder):
    # keyboard lesson: frames plus the real key presses
    k = P.Lesson(desk=False, lines=LINES * 3, home=tmp_path)
    t = 0.0
    for n in range(6):
        frames, presses = simulate(k.prompt, seed=40 + n, start=t)
        pi = 0
        for fr in frames:
            while pi < len(presses) and presses[pi]["t"] <= fr["t"]:
                k.key(presses[pi]["char"], presses[pi]["t"]); pi += 1
            k.frame(fr)
        t = frames[-1]["t"]
        rest, _ = wipe("L", RIGHT, start=t, distance=0, typed_before=False)
        for fr in rest:
            k.frame(fr)
        t = rest[-1]["t"]
    k.close()
    assert k.done >= 4 and len(k.saved) >= 1
    assert P.load_rounds(tmp_path) and P.load_rounds(tmp_path)[0]["presses"]

    # desk lesson with a model: taps are laid along the known sentence
    d = P.Lesson(desk=True, model=model, decoder=decoder, lines=LINES * 3, home=tmp_path)
    t += 1000
    for n in range(4):
        frames, _ = simulate(d.prompt, seed=60 + n, start=t)
        for fr in frames:
            d.frame(fr)
        t = frames[-1]["t"]
        rest, _ = wipe("L", RIGHT, start=t, distance=0, typed_before=False)
        for fr in rest:
            d.frame(fr)
        t = rest[-1]["t"]
    d.close()
    assert d.done == 4, d.note
    assert d.score() > .7
    assert any(r.get("desk") for r in P.load_rounds(tmp_path))

    # fit from what is on disk, save and load the model
    m = P.fit(tmp_path, trees=20)
    again = P.load_model(tmp_path)
    assert again["lag"] == m["lag"] and again["finger"].score([[0.0] * 133]).shape == (1,)
