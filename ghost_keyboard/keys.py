"""Real keypresses into the app in front (macOS), through pynput.

Only a short allow list leaves this file: text, Backspace, and the named keys and Command shortcuts below.
macOS asks once: System Settings > Privacy & Security > Accessibility, for the Terminal you start Ghost Keyboard from.
"""
from __future__ import annotations

import time

from .live import Step

NAMED = ("return", "tab", "backspace", "escape", "left", "right", "up", "down")
# Shortcuts a wrong guess cannot hurt much. Never Q (quit), W (close), H (hide), M (minimize) or Delete.
SAFE_COMMAND = frozenset("szcvxaftl")


class NotAllowed(ValueError):
    pass


class Keys:
    def __init__(self, controller=None, gap=.003):
        if controller is None:
            from pynput.keyboard import Controller
            controller = Controller()
        self.kb, self.gap = controller, gap

    def _key(self, name):
        from pynput.keyboard import Key
        return {"return": Key.enter, "tab": Key.tab, "backspace": Key.backspace, "escape": Key.esc,
                "left": Key.left, "right": Key.right, "up": Key.up, "down": Key.down, "cmd": Key.cmd, "shift": Key.shift}[name]

    def tap(self, key):
        self.kb.press(key)
        self.kb.release(key)
        time.sleep(self.gap)

    def step(self, step: Step):
        """Backspace `back` times, then type the text. Control characters in the text are dropped."""
        for _ in range(min(max(step.back, 0), 200)):
            self.tap(self._key("backspace"))
        for ch in step.text[:500]:
            if ord(ch) >= 32 and ord(ch) != 127:
                self.tap(ch)

    __call__ = step

    def named(self, name: str):
        if name not in NAMED:
            raise NotAllowed(name)
        self.tap(self._key(name))

    def command(self, letter: str, shift: bool = False):
        letter = letter.lower()
        if letter not in SAFE_COMMAND:
            raise NotAllowed(f"Cmd+{letter}")
        mods = [self._key("cmd")] + ([self._key("shift")] if shift else [])
        for m in mods:
            self.kb.press(m)
        try:
            self.tap(letter)
        finally:
            for m in reversed(mods):
                self.kb.release(m)


class Recorder:
    """Stands in for the keyboard in tests and dry runs: keeps what would have been typed."""

    def __init__(self):
        self.text, self.log = "", []

    def __call__(self, step: Step):
        self.log.append(step)
        self.text = self.text[:len(self.text) - step.back] + step.text

    step = __call__

    def named(self, name):
        if name not in NAMED:
            raise NotAllowed(name)
        self.log.append(name)
        if name == "return":
            self.text += "\n"
        elif name == "tab":
            self.text += "\t"

    def command(self, letter, shift=False):
        if letter.lower() not in SAFE_COMMAND:
            raise NotAllowed(f"Cmd+{letter}")
        self.log.append(("cmd", letter.lower(), shift))
