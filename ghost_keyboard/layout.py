"""QWERTY on the desk, in key units: Q is (0, 0), P is (9, 0). Ported from Noboard decoder/layout.js."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Key:
    char: str
    x: float
    y: float
    hand: str | None
    finger: int          # 0 thumb .. 4 little finger


KEYS: list[Key] = []
for _y, _row in enumerate(["qwertyuiop", "asdfghjkl'", "zxcvbnm,.?!"]):
    for _i, _c in enumerate(_row):
        KEYS.append(Key(_c, _i + [0, .25, .75][_y], _y, "L" if _i < 5 else "R", [4, 3, 2, 1, 1, 1, 1, 2, 3, 4, 4][_i]))
SPACE = Key(" ", 4.5, 3, None, 0)
KEYS.append(SPACE)
BY_CHAR = {k.char: k for k in KEYS}
LETTERS = [k for k in KEYS if "a" <= k.char <= "z"]
ALPHABET = {k.char: i for i, k in enumerate(LETTERS)}


def distance2(x: float, y: float, key: Key) -> float:
    dx = max(0.0, abs(x - key.x) - 2) if key is SPACE else x - key.x
    return dx * dx + (y - key.y) ** 2


def nearest(x: float, y: float) -> Key:
    best, low = KEYS[0], float("inf")
    for key in KEYS:
        d = distance2(x, y, key)
        if d < low:
            low, best = d, key
    return best
