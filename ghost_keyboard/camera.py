"""Webcam and hand finder. MediaPipe 1.5 removed the old `mp.solutions.hands`, so this uses the Tasks HandLandmarker.

Frames come out as {'t': ms, 'hands': [{'side': 'L'|'R', 'p': [[x, y]] * 21}]}, pixels, typist's view
(fingers point up), the shape the rest of Ghost Keyboard expects.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "data" / "hand_landmarker.task"


def now_ms() -> float:
    return time.monotonic() * 1000


class HandFinder:
    def __init__(self, model: Path = MODEL):
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO,
            num_hands=4, min_hand_detection_confidence=.2, min_hand_presence_confidence=.2, min_tracking_confidence=.4)
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.last_x: dict[str, float] = {}
        self.stamp = 0

    def close(self):
        self.lm.close()

    def find(self, rgb, t: float) -> list[dict]:
        """rgb: HxWx3 uint8 array, typist's view. Returns the two largest hands, left one first (Noboard's rule)."""
        import mediapipe as mp
        h, w = rgb.shape[:2]
        self.stamp = max(self.stamp + 1, int(t))         # MediaPipe wants strictly rising times
        seen = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.stamp)
        found = [[[q.x * w, q.y * h] for q in hand] for hand in seen.hand_landmarks]
        size = lambda p: math.hypot(p[9][0] - p[0][0], p[9][1] - p[0][1])   # noqa: E731
        both = sorted(sorted(found, key=size, reverse=True)[:2], key=lambda p: p[9][0])
        sides = ["L", "R"]
        if len(both) == 1:                                 # one hand: the one last seen nearest to here
            x = both[0][9][0]
            d = {s: abs(self.last_x[s] - x) if s in self.last_x else math.inf for s in sides}
            sides = [("L" if x < w / 2 else "R") if d["L"] == d["R"] else ("L" if d["L"] < d["R"] else "R")]
        out = []
        for side, p in zip(sides, both):
            self.last_x[side] = p[9][0]
            out.append({"side": side, "p": [[round(a, 2), round(b, 2)] for a, b in p]})
        return out


class Camera:
    """turn=True: the camera sits on the monitor and looks down at you, so the picture is turned upright."""

    def __init__(self, index=0, turn=True, width=1280, height=720):
        import cv2
        api = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, api)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            raise RuntimeError(f"Camera {index} did not open. Allow the camera for Terminal, or try --camera 1.")
        self.turn = turn

    def read(self):
        """-> (bgr image, ms) or (None, ms)."""
        import cv2
        ok, img = self.cap.read()
        t = now_ms()
        if not ok:
            return None, t
        if self.turn:
            img = cv2.rotate(img, cv2.ROTATE_180)
        return img, t

    def close(self):
        self.cap.release()


def list_cameras(top=6) -> list[int]:
    import cv2
    found = []
    for i in range(top):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)
        if cap.isOpened() and cap.read()[0]:
            found.append(i)
        cap.release()
    return found
