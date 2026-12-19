import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

SENTENCES = [
    "the island is six times the size of manhattan", "before you leave, can i ask you something",
    "approximately what number of kanji do you know", "jack has been living in new york for six years",
    "i think we should go home now", "she bought a new car last week", "where did you put the keys",
    "we are going to the beach tomorrow", "tom wants to learn how to swim", "my brother works in a bank",
]


@pytest.fixture(scope="session")
def model():
    from ghost_keyboard import taps as T
    from simhands import simulate
    rounds = []
    for n in range(3):
        frames, presses = simulate(" ".join(SENTENCES * 2), seed=n)
        rounds.append({"frames": frames, "presses": presses})
    return T.train(rounds, trees=120)


@pytest.fixture(scope="session")
def decoder():
    from ghost_keyboard.decoder import Decoder
    return Decoder()
