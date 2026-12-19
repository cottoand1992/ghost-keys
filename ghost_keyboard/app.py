"""Ghost Keyboard on your Mac. Run `python -m ghost_keyboard <step>`:

  check     camera picture with a dot on every fingertip (is the camera placed well?)
  keys      keyboard lesson: type the shown sentences on your real keyboard, in view of the camera (about 10 min)
  desk      desk lesson: type the shown sentences on the bare desk (15-20 min, helps most)
  fit       learn your taps again from all practice (keys and desk do this by themselves)
  type      type on the desk into the app in front. --dry-run shows the words without pressing keys

In the window: q quits. Keep the window visible but click into the app you want to type in for `type`.
"""
from __future__ import annotations

import argparse
import sys
import threading

from . import practice as P
from .camera import Camera, HandFinder, list_cameras, now_ms

COLORS = [(60, 60, 230), (40, 150, 255), (90, 200, 60), (230, 140, 40), (190, 90, 230)]   # thumb .. little, BGR
TIPS = [4, 8, 12, 16, 20]


def draw(img, hands, lines, big=None):
    import cv2
    for h in hands:
        for f, k in enumerate(TIPS):
            x, y = map(int, h["p"][k])
            cv2.circle(img, (x, y), 9, COLORS[f], -1)
            cv2.circle(img, (x, y), 9, (20, 20, 20), 2)
    y = 34
    if big:
        cv2.putText(img, big, (20, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(img, big, (20, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 2, cv2.LINE_AA)
        y += 54
    for line in lines:
        if line:
            cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 20, 20), 1, cv2.LINE_AA)
            y += 30
    return img


def frames(args):
    """Yields (frame, image) from the camera until q is pressed in the window."""
    import cv2
    cam, finder = Camera(args.camera, turn=not args.no_turn), HandFinder()
    try:
        while True:
            img, t = cam.read()
            if img is None:
                continue
            hands = finder.find(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), t)
            yield {"t": t, "hands": hands}, img
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.close()
        finder.close()
        cv2.destroyAllWindows()


def show(img):
    import cv2
    cv2.imshow("Ghost Keyboard", img)


def cmd_check(args):
    if args.list:
        print("Cameras that work:", list_cameras() or "none")
        return
    for fr, img in frames(args):
        show(draw(img, fr["hands"], [f"{len(fr['hands'])} of 2 hands seen. q quits.",
                                     "Both hands, all ten fingertips, fingers pointing up? Then the camera is good."]))


def key_listener(lesson, lock):
    """The real keyboard during a keyboard lesson. macOS asks for Input Monitoring for Terminal once."""
    from pynput import keyboard

    def name(key):
        if isinstance(key, keyboard.KeyCode) and key.char:
            return key.char.lower()
        return {keyboard.Key.space: " ", keyboard.Key.backspace: "backspace", keyboard.Key.enter: "enter"}.get(key, str(key))

    def on_press(key):
        with lock:
            lesson.key(name(key), now_ms())
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    return listener


def run_lesson(args, desk):
    model = P.load_model()
    decoder = None
    if model:
        from .decoder import Decoder
        decoder = Decoder()
    lesson = P.Lesson(desk=desk, model=model, decoder=decoder)
    lock = threading.Lock()
    listener = None if desk else key_listener(lesson, lock)
    fitting = None
    try:
        for fr, img in frames(args):
            with lock:
                lesson.frame(fr)
                n_saved = len(lesson.saved)
            if n_saved and (fitting is None or not fitting.is_alive()) and n_saved != getattr(run_lesson, "fitted", 0):
                run_lesson.fitted = n_saved                          # learn in the background so the camera never stutters
                fitting = threading.Thread(target=_fit_quietly, daemon=True)
                fitting.start()
            score = lesson.score()
            marker = lesson.prompt[:lesson.place] + "|" + lesson.prompt[lesson.place:] if desk and not lesson.still else lesson.prompt
            show(draw(img, fr["hands"], [
                lesson.note,
                f"{lesson.done} sentences. " + (f"Reads {score:.0%} of your words." if score is not None else "Not reading yet.")
                + ("" if desk else "  Press Enter to skip a sentence."),
                "Desk: type on the bare desk. Wipe left with one hand to start the sentence again." if desk else "Type it on your real keyboard.",
            ], big=marker))
    finally:
        if listener:
            listener.stop()
        lesson.close()
    print("Learning from all practice...")
    m = P.fit()
    print(f"Done: {m['presses']} key presses, camera delay {m['lag']} ms, map error {m['error']:.2f} keys.")
    print("Next: python -m ghost_keyboard desk" if not desk else "Next: more desk lessons, or python -m ghost_keyboard type --dry-run")


def _fit_quietly():
    try:
        P.fit()
    except Exception as e:   # not enough practice yet: keep going
        print("Not learned yet:", e)


def cmd_fit(args):
    m = P.fit()
    print(f"Learned from {m['presses']} key presses. Camera delay {m['lag']} ms, map error {m['error']:.2f} keys.")


def cmd_type(args):
    from .decoder import Decoder
    from .keys import Keys, Recorder
    from .session import Session
    model = P.load_model()
    if not model:
        sys.exit("No model yet. Run: python -m ghost_keyboard keys")
    out = Recorder() if args.dry_run else Keys()
    s = Session(model, Decoder(), out)
    print("Typing. Click into the app where the words should go. q in the camera window stops.")
    for fr, img in frames(args):
        s.push(fr)
        big = "Cmd" if s.armed is not None else None
        show(draw(img, fr["hands"], [s.caption()[-90:], s.said,
                                     "Wipe left: delete word.  Wipe right: Return.  Left hand back: Cmd.  Right hand back: Tab."], big=big))
    s.close_sentence()
    if args.dry_run:
        print("Would have typed:\n" + out.text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ghost_keyboard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="camera number (see: check --list)")
    ap.add_argument("--no-turn", action="store_true", help="do not turn the picture (camera does not face you)")
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("check"); c.add_argument("--list", action="store_true"); c.set_defaults(go=cmd_check)
    sub.add_parser("keys").set_defaults(go=lambda a: run_lesson(a, desk=False))
    sub.add_parser("desk").set_defaults(go=lambda a: run_lesson(a, desk=True))
    sub.add_parser("fit").set_defaults(go=cmd_fit)
    t = sub.add_parser("type"); t.add_argument("--dry-run", action="store_true"); t.set_defaults(go=cmd_type)
    args = ap.parse_args(argv)
    from .taps import TrainingError
    try:
        args.go(args)
    except (TrainingError, RuntimeError) as e:
        sys.exit(str(e))
