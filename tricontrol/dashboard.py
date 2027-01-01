"""Composes the 1280x720 dashboard picture (BGR)."""
from __future__ import annotations

import cv2
import numpy as np

from .contracts import RobotState, Source

W, H, SIDE = 1280, 720, 400
MAIN_H = 640
BG, TEXT, MUTED = (27, 22, 16), (242, 238, 232), (190, 176, 160)
GO, STOP, ACCENT = (95, 150, 40), (50, 50, 200), (58, 163, 242)
HINTS = {Source.HAND: "Move: arm   Pinch: magnet on   Open: release   Fist: stop   Open and still: start",
         Source.EYES: "Look left/right: turn   Up/down: reach   Long blink: pick, place, start",
         Source.PHONE: "Use the joysticks on the phone"}

AUTO_HINT = "The arm works alone.   Stop: hold a fist, Space, or the phone"


def text(img, value, at, size=.6, color=TEXT, weight=1):
    cv2.putText(img, value, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def fit(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale and centre-crop to fill exactly."""
    h, w = img.shape[:2]
    scale = max(width / w, height / h)
    img = cv2.resize(img, (max(width, round(w * scale)), max(height, round(h * scale))))
    y, x = (img.shape[0] - height) // 2, (img.shape[1] - width) // 2
    return img[y:y + height, x:x + width]


def compose(main_rgb, gripper_rgb, person_bgr, state: RobotState, message: str | None,
            fps: float | None, status: str = "", measure: tuple[str, str] | None = None,
            counts=None, repeating: bool = False) -> np.ndarray:
    out = np.full((H, W, 3), BG, np.uint8)
    left = W - SIDE
    out[:MAIN_H, :left] = fit(cv2.cvtColor(main_rgb, cv2.COLOR_RGB2BGR), left, MAIN_H)
    out[:300, left:] = fit(person_bgr, SIDE, 300)
    out[300:540, left:] = fit(cv2.cvtColor(gripper_rgb, cv2.COLOR_RGB2BGR), SIDE, 240)
    text(out, "Magnet camera", (left + 12, 324), .5)

    label = f"STOPPED: {state.stop_reason or 'stopped'}" if state.stopped else "REPEATING YOUR MOVEMENT" if repeating else "RUNNING"
    cv2.rectangle(out, (0, 0), (left, 44), STOP if state.stopped else GO, -1)
    text(out, label, (16, 30), .75, weight=2)
    text(out, "SIMULATION", (left - 130, 29), .55)

    if measure:
        cv2.rectangle(out, (0, MAIN_H - 40), (left, MAIN_H), BG, -1)
        text(out, measure[0], (16, MAIN_H - 13), .6)
        (tw, _), _ = cv2.getTextSize(measure[1], cv2.FONT_HERSHEY_SIMPLEX, .6, 2)
        ready = measure[1].endswith("NOW")
        text(out, measure[1], (left - tw - 16, MAIN_H - 13), .6, (120, 230, 130) if ready else ACCENT, 2)

    for i, source in enumerate(Source):
        x = left + 12 + i * 128
        active = source is state.active
        cv2.rectangle(out, (x, 556), (x + 118, 594), ACCENT if active else (62, 52, 42), -1)
        text(out, f"{i + 1} {source.value.title()}", (x + 14, 582), .6, BG if active else MUTED, 2)
    if counts:
        # Digital display of the counting sensor.
        for i, (name, value) in enumerate((("TABLE", counts.table), ("BOX", counts.box), ("TOTAL", counts.total))):
            x = left + 12 + i * 128
            cv2.rectangle(out, (x, 602), (x + 118, 648), (12, 10, 8), -1)
            text(out, name, (x + 8, 630), .45, MUTED)
            text(out, str(value), (x + 64, 637), 1.0 if value < 100 else .8, (120, 230, 130), 2)
    text(out, f"Holding: {state.holding or 'nothing'}", (left + 12, 668), .5)
    text(out, AUTO_HINT if repeating else HINTS[state.active], (16, 676), .6)
    text(out, "1/2/3 control   A repeat   R resume   Space stop   C train   S skip training   N new round   +/- sensitivity   Q quit", (16, 704), .5, MUTED)
    text(out, status.replace("·", "-"), (left + 12, 690), .55, ACCENT)
    text(out, "Camera off" if fps is None else f"Camera {fps:.0f} fps", (left + 12, 711), .45, MUTED)
    if message:
        (tw, _), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        x = max(10, (left - tw) // 2)
        cv2.rectangle(out, (x - 16, 290), (x + tw + 16, 350), BG, -1)
        text(out, message, (x, 331), 1, ACCENT, 2)
    return out
