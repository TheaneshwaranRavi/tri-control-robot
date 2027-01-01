"""Draws tracking results on a camera picture or on a plain dark canvas (BGR)."""
from __future__ import annotations

import cv2
import numpy as np

from .eyes import EyeFeatures
from .hand import HAND_SKELETON

ORANGE, GREEN, RED, GREY = (58, 163, 242), (140, 200, 90), (60, 60, 225), (110, 95, 80)


def canvas(width: int = 640, height: int = 480) -> np.ndarray:
    return np.full((height, width, 3), (34, 27, 20), np.uint8)


def draw(image: np.ndarray, *, landmarks=None, eyes: EyeFeatures | None = None,
         gaze: tuple[float, float] | None = None, blink: float = 0.0,
         stop: bool = False, mirror: bool = True) -> np.ndarray:
    """Return a new image. `gaze` is (person's left, up), each in [-1, 1]."""
    out = cv2.flip(image, 1) if mirror else image.copy()
    h, w = out.shape[:2]

    def px(point) -> tuple[int, int]:
        x = 1 - point[0] if mirror else point[0]
        return round(float(x) * w), round(float(point[1]) * h)

    if landmarks is not None:
        points = [px(p) for p in landmarks]
        for a, b in HAND_SKELETON:
            cv2.line(out, points[a], points[b], RED if stop else GREEN, 3, cv2.LINE_AA)
        for p in points:
            cv2.circle(out, p, 5, ORANGE, -1, cv2.LINE_AA)
    if eyes is not None:
        for iris in (eyes.left_iris, eyes.right_iris):
            if iris is not None:
                cv2.circle(out, px(iris), 9, ORANGE, 2, cv2.LINE_AA)
    if gaze is not None:
        centre, radius = (w - 70, h - 70), 48
        cv2.circle(out, centre, radius, GREY, 2, cv2.LINE_AA)
        # Person's left is image right in the raw picture, image left when mirrored.
        dx = -gaze[0] if mirror else gaze[0]
        tip = (round(centre[0] + dx * radius), round(centre[1] - gaze[1] * radius))
        cv2.arrowedLine(out, centre, tip, ORANGE, 4, cv2.LINE_AA, tipLength=.3)
    if blink > 0:
        cv2.rectangle(out, (20, h - 32), (220, h - 18), GREY, 2)
        cv2.rectangle(out, (20, h - 32), (20 + round(200 * min(blink, 1)), h - 18),
                      RED if blink >= 1 else ORANGE, -1)
    return out
