"""The whole chain on pretend hands: frames in, what the other app would receive out."""
from ghost_keyboard.gestures import BACK, RIGHT
from ghost_keyboard.keys import Recorder
from ghost_keyboard.session import Session
from simhands import simulate, wipe


def run(session, frames):
    for fr in frames:
        session.push(fr)


def still(after, ms=2000):
    """Hands resting, no typing: lets the pause close the sentence."""
    frames, _ = wipe("L", RIGHT, start=after, distance=0, typed_before=False)
    return [f for f in frames if f["t"] < after + ms]


def test_types_sentence_live_then_return(model, decoder):
    out = Recorder()
    s = Session(model, decoder, out)
    frames, _ = simulate("we should ask him about the keys", seed=21, start=0)
    run(s, frames)
    assert out.text.lower().startswith("we should ask him about the ")   # words go out while typing
    run(s, still(frames[-1]["t"]))
    assert out.text.lower() == "we should ask him about the keys "
    w, _ = wipe("R", RIGHT, start=frames[-1]["t"] + 2100, typed_before=False)
    run(s, w)
    assert out.log[-1] == "return" and out.text.endswith("\n")


def test_sticky_command_saves(model, decoder):
    out = Recorder()
    s = Session(model, decoder, out)
    w, _ = wipe("L", BACK, start=0, typed_before=False)
    run(s, w)
    assert s.armed is not None
    run(s, still(w[-1]["t"], 1000))                                      # hand back home, settles
    frames, _ = simulate("s", seed=3, start=w[-1]["t"] + 1000)
    run(s, frames)
    run(s, still(frames[-1]["t"], 800))
    assert ("cmd", "s", False) in out.log
    assert out.text == ""
