# Ghost Keyboard

Type on a bare desk mat. A webcam on top of the monitor watches your hands, and Ghost Keyboard types the words into whatever app is in front, live, on a Mac.

It is a Python port of the method in [Noboard](https://github.com/oehlusbert/noboard) (MIT, see `NOBOARD-LICENSE`): a tap spotter trained on your own hands, then a word reader that finds the words that explain the taps best. Noboard reported 78% of words right with this reader after 20 minutes of desk lessons, on one person's desk.

## Set up on the Mac (once)

Your Mac's `python3` is 3.14, and MediaPipe does not install on it yet, so Ghost Keyboard gets its own Python 3.13.

```
brew install python@3.13 libomp
git clone https://github.com/cottoand1992/ghost-keyboard ~/Projects/ghost-keyboard
cd ~/Projects/ghost-keyboard
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

macOS asks for three permissions for Terminal, each once. Say yes, then run the step again:

| Permission | Needed for |
| --- | --- |
| Camera | everything |
| Input Monitoring | `keys` (it reads your real keyboard to learn) |
| Accessibility | `type` (it presses keys in other apps) |

## Use it

Run each step from `~/Projects/ghost-keyboard`. Press `q` in the camera window to stop.

1. `.venv/bin/python -m ghost_keyboard check` shows a dot on every fingertip. Tilt the camera until both hands and all ten fingertips show, fingers pointing up in the picture. Wrong camera? `check --list`, then add `--camera 1` (before the step name) to every command.
2. `.venv/bin/python -m ghost_keyboard keys` is about 10 minutes of typing the shown sentences on your real keyboard. It learns what your taps look like.
3. `.venv/bin/python -m ghost_keyboard desk` is 15 to 20 minutes of typing the sentences on the bare desk. This helps more than anything else. The line shows how much it reads right.
4. `.venv/bin/python -m ghost_keyboard type --dry-run` shows what it would type, without pressing keys. When that looks good, drop `--dry-run`, click into any app and type on the desk.

## While typing

| Do this | Gets you |
| --- | --- |
| Type, then pause about 1.5 s | Each word appears as you start the next one, and it fixes a word with Backspace if the rest of the sentence changes its mind |
| Quick wipe to the left with one hand | Delete the last word |
| Quick wipe to the right with one hand | Return |
| Pull your left hand back toward you, then tap one key | Command plus that key, after a half-second preview. Only Cmd+S, Z, C, V, X, A, F, T, L. A wipe left cancels |
| Pull your right hand back toward you | Tab |

The other hand must stay still on the desk during a wipe, so reaching for the mouse is not a wipe. Return, Tab and Command never come from reading taps, so a misread letter can never send a message.

## How it is built

| Part | File | Checked |
| --- | --- | --- |
| Word reader | `ghost_keyboard/decoder.py` | Same output as Noboard's on 160 test runs |
| Tap spotter (LightGBM on the 200 ms before and 167 ms after each fingertip) | `ghost_keyboard/taps.py` | Same features, keyboard map and camera delay as Noboard's |
| Wipes | `ghost_keyboard/gestures.py` | Wipe left fires on the same frames as Noboard's |
| Live typing with Backspace fixes | `ghost_keyboard/live.py`, `session.py`, `keys.py` | Tested on pretend hands |
| Keyboard and desk lessons, practice on disk | `ghost_keyboard/practice.py` | Tested on pretend hands |
| Camera and hand finder (MediaPipe 1.5 Tasks) | `ghost_keyboard/camera.py`, `app.py` | Not yet run on the Mac |

Practice and your model are kept in `~/.ghost-keyboard/`. Nothing leaves your Mac.

Tests: `.venv/bin/python -m pytest -q`. `tests/simhands.py` makes pretend ten-finger typing so the whole chain can be tested without a camera.

`data/english.bin` and `data/sentences.txt` come from [Tatoeba](https://tatoeba.org) sentences, CC BY 2.0 FR. `data/hand_landmarker.task` is Google's MediaPipe hand model, Apache 2.0.
