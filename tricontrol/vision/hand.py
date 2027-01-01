"""Hand tracking to ControlIntent (MediaPipe Tasks HandLandmarker + pure HandController).

Coordinate convention (raw, unmirrored camera image, person facing the camera):
- x increases toward the camera's right, which is the PERSON'S LEFT -> +arm_y.
- y increases downward, so decreasing y (hand moving up) -> +arm_z.
- palm size increases as the hand moves closer to the camera -> +arm_x (away from robot).
Mirroring is strictly for display and never alters ControlIntent direction.

All timing in HandController uses the caller-supplied ``stamp`` (never the system clock).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from tricontrol.contracts import ControlIntent, Source
from tricontrol.vision.filters import OneEuroFilter, apply_deadzone, scaled_range

DEFAULT_HAND_MODEL = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"

NUM_HAND_LANDMARKS = 21
PALM_METRES = 0.09  # typical wrist-to-middle-knuckle length

# MediaPipe 21-point hand landmark indices (same layout as reference_hand_teleop)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
NON_THUMB_FINGERS = (
    (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
)

HAND_SKELETON: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky + palm
)


@dataclass(frozen=True)
class HandConfig:
    # Calibrated default centre in normalized raw-image coordinates + wrist-to-middle-MCP size.
    center_x: float = 0.50
    center_y: float = 0.50
    center_size: float = 0.16

    # Mapping spans (raw offset corresponding to full-scale 1.0) and dead zones.
    xy_range: float = 0.14
    xy_deadzone: float = 0.02
    # Hand size is compared as a ratio (natural log), so it works at any distance.
    size_range: float = 0.40
    size_deadzone: float = 0.14
    # An axis weaker than this share of the strongest one is ignored, so moving sideways
    # does not also push or pull the arm.
    axis_lock: float = 0.5
    # Trained full-scale reach for each direction; None uses the values above.
    range_left: float | None = None
    range_right: float | None = None
    range_up: float | None = None
    range_down: float | None = None
    range_near: float | None = None
    range_far: float | None = None
    min_palm_size: float = 0.03
    # Camera width / height. Lengths are measured in units of image height.
    aspect: float = 4.0 / 3.0

    # One Euro filter parameters for palm (x, y, size).
    filter_min_cutoff: float = 2.5
    filter_beta: float = 0.04
    filter_d_cutoff: float = 1.0

    # Pinch hysteresis on (thumb_tip <-> index_tip) / palm_size.
    pinch_close_ratio: float = 0.35
    pinch_open_ratio: float = 0.50

    # Fingers must stay open this long to release, so a loose pinch does not drop an object.
    release_hold_s: float = 0.3

    # Curl/extension thresholds on tip_to_wrist / pip_to_wrist.
    fist_curl_ratio: float = 0.92
    open_extend_ratio: float = 1.08
    # Maximum palm centre drift allowed while holding open palm steady to resume.
    open_steady_tol: float = 0.08

    # Timers (seconds, measured purely from passed stamps).
    resume_hold_s: float = 0.5
    # The arm halts on the first fist frame; the latched stop needs the fist to last this long,
    # so one misread picture cannot lock the robot.
    fist_hold_s: float = 0.12
    lost_timeout_s: float = 0.5


@dataclass(frozen=True)
class HandObservation:
    """Raw output for one detected hand from a tracker backend."""

    landmarks: np.ndarray  # (21, 2) or (21, 3) normalized raw image coords
    handedness: str | None = None
    handedness_score: float | None = None
    world: np.ndarray | None = None  # (21, 3) metres


def _to_xy(landmarks: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray | None:
    try:
        arr = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] != NUM_HAND_LANDMARKS or arr.shape[1] < 2:
        return None
    xy = arr[:, :2]
    if not np.isfinite(xy).all():
        return None
    return xy


def palm_center(xy: np.ndarray) -> tuple[float, float]:
    pts = xy[list(PALM_POINTS)]
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def palm_size(xy: np.ndarray) -> float:
    return float(np.linalg.norm(xy[MIDDLE_MCP] - xy[WRIST]))


def pinch_ratio(xy: np.ndarray) -> float:
    size = palm_size(xy)
    if size <= 1e-6:
        return math.inf
    return float(np.linalg.norm(xy[THUMB_TIP] - xy[INDEX_TIP])) / size


def to_shape(flat: np.ndarray, world: np.ndarray | None) -> np.ndarray:
    """Points for judging the hand's pose. 3D points do not shrink when fingers tilt to the camera."""
    return flat if world is None else np.asarray(world, dtype=np.float64)


def hand_scale(flat: np.ndarray, world: np.ndarray | None) -> float:
    """Palm length in the picture. With 3D points it stays the same when the hand tilts."""
    if world is not None:
        w = np.asarray(world, dtype=np.float64)[:, :2]
        spread = float(np.linalg.norm(w - w.mean(axis=0)))
        if spread > 0.05:
            return float(np.linalg.norm(flat - flat.mean(axis=0))) / spread * PALM_METRES
    return palm_size(flat)


def finger_ratios(points: np.ndarray) -> list[float]:
    """Tip-to-wrist over middle-joint-to-wrist distance for each finger; small means curled."""
    wrist = points[WRIST]
    return [float(np.linalg.norm(points[tip] - wrist)) / max(1e-6, float(np.linalg.norm(points[pip] - wrist)))
            for _mcp, pip, _dip, tip in NON_THUMB_FINGERS]


def is_fist(points: np.ndarray, curl_ratio: float = 0.92) -> bool:
    """True when all four non-thumb fingers are curled toward the wrist."""
    return max(finger_ratios(points)) <= curl_ratio


def is_open_palm(points: np.ndarray, extend_ratio: float = 1.08,
                 min_pinch_ratio: float = 0.50) -> bool:
    """True when all four non-thumb fingers are extended and hand is not pinching."""
    return min(finger_ratios(points)) >= extend_ratio and pinch_ratio(points) >= min_pinch_ratio


class HandController:
    """Pure stateful mapper from hand landmarks to ControlIntent (no clock, no camera)."""

    def __init__(self, config: HandConfig | None = None) -> None:
        self.cfg = config or HandConfig()
        self.sensitivity = 1.0
        if self.cfg.pinch_close_ratio >= self.cfg.pinch_open_ratio:
            raise ValueError("pinch_close_ratio must be < pinch_open_ratio")
        self._center_x = self.cfg.center_x
        self._center_y = self.cfg.center_y
        self._center_size = self.cfg.center_size

        self._fx = OneEuroFilter(self.cfg.filter_min_cutoff, self.cfg.filter_beta,
                                 self.cfg.filter_d_cutoff)
        self._fy = OneEuroFilter(self.cfg.filter_min_cutoff, self.cfg.filter_beta,
                                 self.cfg.filter_d_cutoff)
        self._fs = OneEuroFilter(self.cfg.filter_min_cutoff, self.cfg.filter_beta,
                                 self.cfg.filter_d_cutoff)

        self._last_stamp: float | None = None
        self._last_seen_stamp: float | None = None
        self._last_intent: ControlIntent | None = None

        self._pinched = False
        # Grip stays unchanged until a pinch is seen, so opening the hand after a stop
        # or lost tracking cannot drop a held object.
        self._grip_armed = False
        self._open_start_stamp: float | None = None
        self._open_anchor: tuple[float, float] | None = None
        self._resume_fired = False
        self._fist_start: float | None = None
        self._release_start: float | None = None
        self._last_gesture: str = "none"
        self._out_of_order_count = 0

    @property
    def center(self) -> tuple[float, float, float]:
        return (self._center_x, self._center_y, self._center_size)

    @property
    def pinched(self) -> bool:
        return self._pinched

    @property
    def gesture(self) -> str:
        return self._last_gesture

    @property
    def out_of_order_count(self) -> int:
        return self._out_of_order_count

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._fs.reset()
        self._last_stamp = None
        self._last_seen_stamp = None
        self._last_intent = None
        self._pinched = False
        # Grip stays unchanged until a pinch is seen, so opening the hand after a stop
        # or lost tracking cannot drop a held object.
        self._grip_armed = False
        self._open_start_stamp = None
        self._open_anchor = None
        self._resume_fired = False
        self._fist_start: float | None = None
        self._release_start: float | None = None
        self._last_gesture = "none"
        self._out_of_order_count = 0

    def apply(self, config: HandConfig) -> None:
        """Use a trained profile."""
        self.cfg = config
        self._center_x, self._center_y = config.center_x, config.center_y
        self._center_size = config.center_size
        self.reset()

    def rearm(self) -> None:
        """An open hand that is already held still may give the start signal again."""
        self._reset_open_hold()

    def recentre(self) -> None:
        """Make the hand's present position and distance the neutral point."""
        if self._fx.last_value is not None:
            self._center_x = self._fx.last_value
            self._center_y = self._fy.last_value
            self._center_size = self._fs.last_value

    def _shape(self, xy: np.ndarray) -> np.ndarray:
        return xy * (self.cfg.aspect, 1.0)

    def _disarm_grip(self) -> None:
        self._pinched = self._grip_armed = False
        self._release_start = None

    def _stale_response(self) -> ControlIntent:
        if self._last_intent is None:
            return ControlIntent(source=Source.HAND, stamp=0.0, valid=False)
        prev = self._last_intent
        return ControlIntent(
            source=Source.HAND,
            stamp=prev.stamp,
            valid=prev.valid,
            stop=False,
            drive=0.0,
            turn=0.0,
            arm_x=prev.arm_x,
            arm_y=prev.arm_y,
            arm_z=prev.arm_z,
            grip=prev.grip,
            confirm=False,
            resume=False,
        )

    def _reset_open_hold(self) -> None:
        self._open_start_stamp = None
        self._open_anchor = None
        self._resume_fired = False

    def _missing_intent(self, stamp: float) -> ControlIntent:
        self._fist_start = None
        self._reset_open_hold()
        self._last_gesture = "none"
        if self._last_seen_stamp is None:
            valid = False
        else:
            valid = (stamp - self._last_seen_stamp) < self.cfg.lost_timeout_s
        if not valid:
            self._disarm_grip()
            self._fx.reset()
            self._fy.reset()
            self._fs.reset()
        intent = ControlIntent(
            source=Source.HAND,
            stamp=stamp,
            valid=valid,
            stop=False,
            drive=0.0,
            turn=0.0,
            arm_x=0.0,
            arm_y=0.0,
            arm_z=0.0,
            grip=None,
            confirm=False,
            resume=False,
        )
        self._last_intent = intent
        return intent

    def update(self, landmarks: np.ndarray | Sequence[Sequence[float]] | None,
               handedness: str | None, stamp: float,
               world: np.ndarray | None = None) -> ControlIntent:
        """Process one frame of raw (unmirrored) hand landmarks at monotonic ``stamp``."""
        stamp = float(stamp)
        if not math.isfinite(stamp):
            self._out_of_order_count += 1
            return self._stale_response()

        if self._last_stamp is not None and stamp <= self._last_stamp:
            self._out_of_order_count += 1
            return self._stale_response()

        # Accept handedness only for metadata validation; direction never flips by hand.
        if handedness is not None:
            h_norm = handedness.strip().lower()
            if h_norm not in ("left", "right"):
                h_norm = None
            _ = h_norm

        self._last_stamp = stamp

        xy = None if landmarks is None else _to_xy(landmarks)
        if xy is None:
            return self._missing_intent(stamp)

        flat = self._shape(xy)
        if world is not None and not np.isfinite(world).all():
            world = None
        shape = to_shape(flat, world)
        raw_size = hand_scale(flat, world)
        if raw_size < self.cfg.min_palm_size:
            return self._missing_intent(stamp)

        self._last_seen_stamp = stamp

        # A fist halts motion at once and latches a stop when held.
        if is_fist(shape, self.cfg.fist_curl_ratio):
            self._reset_open_hold()
            if self._fist_start is None:
                self._fist_start = stamp
            stop = stamp - self._fist_start >= self.cfg.fist_hold_s
            if stop:
                self._disarm_grip()
            self._last_gesture = "fist"
            intent = ControlIntent(
                source=Source.HAND,
                stamp=stamp,
                valid=True,
                stop=stop,
                drive=0.0,
                turn=0.0,
                arm_x=0.0,
                arm_y=0.0,
                arm_z=0.0,
                grip=None,
                confirm=False,
                resume=False,
            )
            self._last_intent = intent
            return intent

        self._fist_start = None

        # Filter raw palm position & size with One Euro filters.
        raw_x, raw_y = palm_center(xy)
        px = self._fx.update(raw_x, stamp)
        py = self._fy.update(raw_y, stamp)
        ps = self._fs.update(raw_size, stamp)

        # Open palm steady for resume_hold_s emits exactly one resume event.
        resume = False
        if is_open_palm(shape, self.cfg.open_extend_ratio, self.cfg.pinch_open_ratio):
            self._last_gesture = "open_palm"
            if self._open_start_stamp is None or self._open_anchor is None:
                self._open_start_stamp = stamp
                self._open_anchor = (px, py)
                self._resume_fired = False
            else:
                drift = math.hypot(px - self._open_anchor[0], py - self._open_anchor[1])
                if drift > self.cfg.open_steady_tol:
                    self._open_start_stamp = stamp
                    self._open_anchor = (px, py)
                    self._resume_fired = False
                elif (not self._resume_fired
                      and (stamp - self._open_start_stamp) >= self.cfg.resume_hold_s):
                    resume = True
                    self._resume_fired = True
        else:
            self._reset_open_hold()
            self._last_gesture = "tracking"

        # Pinch hysteresis.
        pr = pinch_ratio(shape)
        if not self._pinched and pr <= self.cfg.pinch_close_ratio:
            self._pinched = self._grip_armed = True
        if pr < self.cfg.pinch_open_ratio:
            self._release_start = None
        elif self._pinched:
            if self._release_start is None:
                self._release_start = stamp
            if stamp - self._release_start >= self.cfg.release_hold_s:
                self._pinched = False
        if self._pinched:
            self._last_gesture = "pinch"

        # Map offsets to arm velocity:
        #   raw image +x == person's left == +arm_y
        #   raw image -y == up            == +arm_z
        #   larger palm  == closer/push   == +arm_x (away from robot)
        dx = px - self._center_x
        dy = self._center_y - py
        ds = math.log(max(ps, 1e-6) / self._center_size)

        c, xy_dead = self.cfg, self.cfg.xy_deadzone

        def axis(offset: float, dead: float, trained: float | None, default: float) -> float:
            return apply_deadzone(offset, dead, scaled_range(dead, trained or default, self.sensitivity))

        arm_y = axis(dx, xy_dead, c.range_left if dx > 0 else c.range_right, c.xy_range)
        arm_z = axis(dy, xy_dead, c.range_up if dy > 0 else c.range_down, c.xy_range)
        arm_x = axis(ds, c.size_deadzone, c.range_near if ds > 0 else c.range_far, c.size_range)
        strongest = max(abs(arm_x), abs(arm_y), abs(arm_z))
        arm_x, arm_y, arm_z = (v if abs(v) >= c.axis_lock * strongest else 0.0 for v in (arm_x, arm_y, arm_z))

        intent = ControlIntent(
            source=Source.HAND,
            stamp=stamp,
            valid=True,
            stop=False,
            drive=0.0,
            turn=0.0,
            arm_x=arm_x,
            arm_y=arm_y,
            arm_z=arm_z,
            grip=(1.0 if self._pinched else 0.0) if self._grip_armed else None,
            confirm=False,
            resume=resume,
        )
        self._last_intent = intent
        return intent


class MediaPipeHandTracker:
    """Thin wrapper over MediaPipe Tasks HandLandmarker (VIDEO mode)."""

    def __init__(self, model_path: str | Path = DEFAULT_HAND_MODEL, *,
                 max_hands: int = 1, min_detection_conf: float = 0.5,
                 min_tracking_conf: float = 0.5) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand landmarker model not found at {model_path}. "
                "Do not download automatically inside tasks; report the missing model."
            )
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._cv2 = cv2
        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path),
                                     delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_conf,
            min_hand_presence_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._ts_origin: float | None = None
        self._last_ts_ms = -1

    def _timestamp_ms(self, stamp: float) -> int:
        if self._ts_origin is None:
            self._ts_origin = stamp
        ts_ms = int(round((stamp - self._ts_origin) * 1000.0))
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        return ts_ms

    def detect(self, frame_bgr: np.ndarray, stamp: float) -> HandObservation | None:
        rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        out = self._landmarker.detect_for_video(image, self._timestamp_ms(stamp))
        if not out.hand_landmarks:
            return None
        lms = out.hand_landmarks[0]
        arr = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
        label: str | None = None
        hscore: float | None = None
        if out.handedness and out.handedness[0]:
            cat = out.handedness[0][0]
            label = (cat.category_name or "").strip().lower() or None
            hscore = float(cat.score)
        world = None
        if out.hand_world_landmarks:
            world = np.array([[p.x, p.y, p.z] for p in out.hand_world_landmarks[0]], dtype=np.float64)
        return HandObservation(landmarks=arr, handedness=label, handedness_score=hscore, world=world)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "MediaPipeHandTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
