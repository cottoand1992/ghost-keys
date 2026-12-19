# Ghost Keyboard

Type on a bare desk mat. A webcam above the desk watches your hands, and Ghost Keyboard types the words into whatever app is in front, live, on a Mac.

Python port of the method in [Noboard](https://github.com/oehlusbert/noboard) (MIT, see `NOBOARD-LICENSE`): a tap spotter trained on your own hands, then a word reader that finds the words that explain the taps best.

## Status

| Part | File | State |
| --- | --- | --- |
| Word reader | `ghost_keyboard/decoder.py` | Done. Same output as Noboard's on 160 test runs |
| Live typing (word by word, fixes with Backspace) | `ghost_keyboard/live.py` | Done, tested |
| Tap spotter (LightGBM on the motion around each fingertip) | `ghost_keyboard/taps.py` | Done. Same features, keyboard map and camera delay as Noboard's; reads pretend typing end to end |
| Wipe gestures: left deletes a word, right is Return, pull back for Command (left) or Tab (right) | `ghost_keyboard/gestures.py` | Done. Wipe left fires on exactly the same frames as Noboard's |
| Live session: taps to words to keys, sticky Command with a safe list | `ghost_keyboard/session.py`, `keys.py` | Done, tested on pretend hands |
| Camera app: keyboard training, desk lessons, live typing | | Next |

## Tests

```
pip install -r requirements.txt
python3 -m pytest -q
```

`data/english.bin` is derived from [Tatoeba](https://tatoeba.org) sentences, CC BY 2.0 FR.
