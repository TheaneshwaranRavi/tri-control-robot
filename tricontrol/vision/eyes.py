"""Eye gaze and blink tracking to ControlIntent (FaceLandmarker + pure EyeController).

Direction convention (person facing the webcam):
- Looking to the PERSON'S OWN LEFT  -> +gaze_x -> +turn (robot turns left / CCW).
- Looking to the PERSON'S OWN RIGHT -> -gaze_x -> -turn (robot turns right / CW).
- Looking UP                        -> +gaze_y -> +drive (forward).
- Looking DOWN                      -> -gaze_y -> -drive (backward).
Mirroring affects display only and never alters gaze or ControlIntent direction.

All timing in EyeController uses the caller-supplied ``stamp`` (never the system clock).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from tricontrol.contracts import ControlIntent, Source
from tricontrol.vision.filters import OneEuroFilter, apply_deadzone, scaled_range

DEFAULT_FACE_MODEL = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"

# MediaPipe FaceLandmarker 478-point iris indices (unmirrored image coords:
# image-left is the person's right eye; image-right is the person's left eye).
RIGHT_IRIS_CENTER = 468
RIGHT_IRIS_RING = (469, 470, 471, 472)
LEFT_IRIS_CENTER = 473
LEFT_IRIS_RING = (474, 475, 476, 477)

REQUIRED_CALIBRATION_DIRECTIONS = ("centre", "left", "right", "up", "down")


@dataclass(frozen=True)
class EyeFeatures:
    """Extracted eye features for one frame."""

    gaze_x: float          # + = person's own left, - = person's own right
    gaze_y: float          # + = up, - = down
    left_blink: float      # [0, 1], 1 = closed
    right_blink: float     # [0, 1], 1 = closed
    left_iris: tuple[float, float] | None = None   # normalized raw image coords
    right_iris: tuple[float, float] | None = None  # normalized raw image coords


@dataclass(frozen=True)
class EyeCalibration:
    center_x: float
    center_y: float
    left_span: float   # positive: left_x - center_x
    right_span: float  # positive: center_x - right_x
    up_span: float     # positive: up_y - center_y
    down_span: float   # positive: center_y - down_y


@dataclass(frozen=True)
class EyeConfig:
    # Large centre dead zone in calibrated [-1, 1] gaze space.
    deadzone_x: float = 0.30
    deadzone_y: float = 0.30

    # One Euro smoothing parameters for calibrated gaze.
    filter_min_cutoff: float = 1.0
    filter_beta: float = 0.02
    filter_d_cutoff: float = 1.0

    # Blink hysteresis thresholds (both eyes must cross close_thresh to count as closed).
    blink_close_thresh: float = 0.55
    blink_open_thresh: float = 0.40

    # Eye-closure timing rules (seconds, measured from passed stamps).
    normal_blink_max_s: float = 0.4
    confirm_min_s: float = 0.8
    confirm_max_s: float = 1.5
    lost_timeout_s: float = 0.2

    # Calibration quality gates.
    min_calibration_samples: int = 3
    min_calibration_separation: float = 0.15
    max_calibration_std: float = 0.25


def features_from_blendshapes(
    blendshapes: Mapping[str, float],
    *,
    left_iris: tuple[float, float] | None = None,
    right_iris: tuple[float, float] | None = None,
) -> EyeFeatures:
    """Convert MediaPipe ARKit-named face blendshape scores into EyeFeatures.

    In MediaPipe FaceLandmarker blendshapes, Left/Right refer to the PERSON'S own
    left and right eyes:
    - eyeLookOutLeft and eyeLookInRight increase when looking to the person's own LEFT.
    - eyeLookOutRight and eyeLookInLeft increase when looking to the person's own RIGHT.
    """
    def _get(name: str) -> float:
        return float(blendshapes.get(name, 0.0))

    look_left = 0.5 * (_get("eyeLookOutLeft") + _get("eyeLookInRight"))
    look_right = 0.5 * (_get("eyeLookOutRight") + _get("eyeLookInLeft"))
    look_up = 0.5 * (_get("eyeLookUpLeft") + _get("eyeLookUpRight"))
    look_down = 0.5 * (_get("eyeLookDownLeft") + _get("eyeLookDownRight"))

    return EyeFeatures(
        gaze_x=look_left - look_right,
        gaze_y=look_up - look_down,
        left_blink=_get("eyeBlinkLeft"),
        right_blink=_get("eyeBlinkRight"),
        left_iris=left_iris,
        right_iris=right_iris,
    )


def _normalize_samples(raw: Sequence[EyeFeatures | tuple[float, float]]) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, EyeFeatures):
            gx, gy = float(item.gaze_x), float(item.gaze_y)
        else:
            if len(item) != 2:
                raise ValueError(f"Expected (gaze_x, gaze_y) pair, got {item!r}")
            gx, gy = float(item[0]), float(item[1])
        if not (math.isfinite(gx) and math.isfinite(gy)):
            raise ValueError("Calibration samples contain non-finite gaze values")
        pts.append((gx, gy))
    return np.asarray(pts, dtype=np.float64)


def compute_eye_calibration(
    samples: Mapping[str, Sequence[EyeFeatures | tuple[float, float]]],
    *,
    min_samples: int = 3,
    min_separation: float = 0.15,
    max_std: float = 0.25,
) -> EyeCalibration:
    """Build and strictly validate EyeCalibration from centre/left/right/up/down samples."""
    normalized: dict[str, np.ndarray] = {}
    for key, vals in samples.items():
        canon = "centre" if key == "center" else key
        normalized[canon] = _normalize_samples(vals)

    for direction in REQUIRED_CALIBRATION_DIRECTIONS:
        if direction not in normalized:
            raise ValueError(f"Calibration missing required direction {direction!r}")
        arr = normalized[direction]
        if len(arr) < min_samples:
            raise ValueError(
                f"Calibration direction {direction!r} needs at least {min_samples} samples, "
                f"got {len(arr)}"
            )
        std_x, std_y = float(np.std(arr[:, 0])), float(np.std(arr[:, 1]))
        if std_x > max_std or std_y > max_std:
            raise ValueError(
                f"Calibration direction {direction!r} is too noisy "
                f"(std_x={std_x:.3f}, std_y={std_y:.3f}, max={max_std:.3f})"
            )

    cx, cy = np.median(normalized["centre"], axis=0)
    lx, _ = np.median(normalized["left"], axis=0)
    rx, _ = np.median(normalized["right"], axis=0)
    _, uy = np.median(normalized["up"], axis=0)
    _, dy = np.median(normalized["down"], axis=0)

    left_span = float(lx - cx)
    right_span = float(cx - rx)
    up_span = float(uy - cy)
    down_span = float(cy - dy)

    if left_span < min_separation:
        raise ValueError(
            f"Unusable left calibration: expected left gaze_x > centre_x by >= {min_separation}, "
            f"got {left_span:.3f} (check that input is not mirrored or swapped)"
        )
    if right_span < min_separation:
        raise ValueError(
            f"Unusable right calibration: expected right gaze_x < centre_x by >= {min_separation}, "
            f"got {right_span:.3f} (check that input is not mirrored or swapped)"
        )
    if up_span < min_separation:
        raise ValueError(
            f"Unusable up calibration: expected up gaze_y > centre_y by >= {min_separation}, "
            f"got {up_span:.3f}"
        )
    if down_span < min_separation:
        raise ValueError(
            f"Unusable down calibration: expected down gaze_y < centre_y by >= {min_separation}, "
            f"got {down_span:.3f}"
        )

    return EyeCalibration(
        center_x=float(cx),
        center_y=float(cy),
        left_span=left_span,
        right_span=right_span,
        up_span=up_span,
        down_span=down_span,
    )


class EyeController:
    """Pure stateful mapper from EyeFeatures to ControlIntent (no clock, no camera)."""

    def __init__(self, config: EyeConfig | None = None,
                 calibration: EyeCalibration | None = None) -> None:
        self.cfg = config or EyeConfig()
        self.sensitivity = 1.0
        if self.cfg.blink_open_thresh >= self.cfg.blink_close_thresh:
            raise ValueError("blink_open_thresh must be < blink_close_thresh")
        self._calibration = calibration or EyeCalibration(
            center_x=0.0, center_y=0.0,
            left_span=1.0, right_span=1.0,
            up_span=1.0, down_span=1.0,
        )
        self._fx = OneEuroFilter(self.cfg.filter_min_cutoff, self.cfg.filter_beta,
                                 self.cfg.filter_d_cutoff)
        self._fy = OneEuroFilter(self.cfg.filter_min_cutoff, self.cfg.filter_beta,
                                 self.cfg.filter_d_cutoff)

        self._last_stamp: float | None = None
        self._last_seen_stamp: float | None = None
        self._last_intent: ControlIntent | None = None

        self._eyes_closed = False
        self._closure_start_stamp: float | None = None
        self._closure_duration = 0.0
        self._closure_stopped = False
        self._blink_state = "open"
        self._out_of_order_count = 0

    @property
    def calibration(self) -> EyeCalibration:
        return self._calibration

    @property
    def eyes_closed(self) -> bool:
        return self._eyes_closed

    @property
    def closure_duration(self) -> float:
        return self._closure_duration

    @property
    def blink_state(self) -> str:
        """One of: 'open', 'blink', 'hold', 'confirm', 'stop'."""
        return self._blink_state

    @property
    def blink_progress(self) -> float:
        """Closure progress normalized to [0, 1] relative to confirm_max_s (1.5 s)."""
        if not self._eyes_closed or self.cfg.confirm_max_s <= 0.0:
            return 0.0
        return max(0.0, min(1.0, self._closure_duration / self.cfg.confirm_max_s))

    @property
    def out_of_order_count(self) -> int:
        return self._out_of_order_count

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._last_stamp = None
        self._last_seen_stamp = None
        self._last_intent = None
        self._eyes_closed = False
        self._closure_start_stamp = None
        self._closure_duration = 0.0
        self._closure_stopped = False
        self._blink_state = "open"
        self._out_of_order_count = 0

    def calibrate(
        self,
        samples: Mapping[str, Sequence[EyeFeatures | tuple[float, float]]],
    ) -> EyeCalibration:
        """Validate and apply gaze calibration. Raises ValueError without changing state if bad."""
        cal = compute_eye_calibration(
            samples,
            min_samples=self.cfg.min_calibration_samples,
            min_separation=self.cfg.min_calibration_separation,
            max_std=self.cfg.max_calibration_std,
        )
        self._calibration = cal
        self._fx.reset()
        self._fy.reset()
        return cal

    def _apply_calibration(self, gx: float, gy: float) -> tuple[float, float]:
        c = self._calibration
        dx = gx - c.center_x
        nx = dx / c.left_span if dx >= 0.0 else dx / c.right_span
        dy = gy - c.center_y
        ny = dy / c.up_span if dy >= 0.0 else dy / c.down_span
        return max(-1.0, min(1.0, nx)), max(-1.0, min(1.0, ny))

    def _stale_response(self) -> ControlIntent:
        if self._last_intent is None:
            return ControlIntent(source=Source.EYES, stamp=0.0, valid=False)
        prev = self._last_intent
        return ControlIntent(
            source=Source.EYES,
            stamp=prev.stamp,
            valid=prev.valid,
            stop=False,
            drive=prev.drive,
            turn=prev.turn,
            arm_x=0.0,
            arm_y=0.0,
            arm_z=0.0,
            grip=None,
            confirm=False,
            resume=False,
        )

    def _clear_closure(self) -> None:
        self._eyes_closed = False
        self._closure_start_stamp = None
        self._closure_duration = 0.0
        self._closure_stopped = False
        self._blink_state = "open"

    def _missing_intent(self, stamp: float) -> ControlIntent:
        self._clear_closure()
        if self._last_seen_stamp is None:
            valid = False
        else:
            valid = (stamp - self._last_seen_stamp) < self.cfg.lost_timeout_s
        if not valid:
            self._fx.reset()
            self._fy.reset()
        intent = ControlIntent(
            source=Source.EYES,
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

    def update(self, features: EyeFeatures | None, stamp: float) -> ControlIntent:
        """Process one frame of EyeFeatures at monotonic ``stamp``."""
        stamp = float(stamp)
        if not math.isfinite(stamp):
            self._out_of_order_count += 1
            return self._stale_response()

        if self._last_stamp is not None and stamp <= self._last_stamp:
            self._out_of_order_count += 1
            return self._stale_response()

        self._last_stamp = stamp

        if features is None:
            return self._missing_intent(stamp)

        vals = (features.gaze_x, features.gaze_y, features.left_blink, features.right_blink)
        if not all(math.isfinite(v) for v in vals):
            return self._missing_intent(stamp)

        self._last_seen_stamp = stamp

        both_closed = (
            features.left_blink >= self.cfg.blink_close_thresh
            and features.right_blink >= self.cfg.blink_close_thresh
        )
        both_open = (
            features.left_blink <= self.cfg.blink_open_thresh
            and features.right_blink <= self.cfg.blink_open_thresh
        )

        confirm = False
        stop = False

        if not self._eyes_closed:
            if both_closed:
                self._eyes_closed = True
                self._closure_start_stamp = stamp
                self._closure_duration = 0.0
                self._closure_stopped = False
                self._blink_state = "blink"
        else:
            assert self._closure_start_stamp is not None
            dur = stamp - self._closure_start_stamp
            if both_open:
                # Eyes just reopened: check which duration zone we ended in.
                if (not self._closure_stopped
                        and self.cfg.confirm_min_s <= dur <= self.cfg.confirm_max_s):
                    confirm = True
                self._clear_closure()
            else:
                self._closure_duration = dur
                if dur > self.cfg.confirm_max_s:
                    stop = True
                    self._closure_stopped = True
                    self._blink_state = "stop"
                elif dur >= self.cfg.confirm_min_s:
                    self._blink_state = "confirm"
                elif dur >= self.cfg.normal_blink_max_s:
                    self._blink_state = "hold"
                else:
                    self._blink_state = "blink"

        if self._eyes_closed:
            # During any eye closure, drive and turn are 0 and the gaze smoother
            # stays frozen so short blinks (< 0.4 s) do not disturb tracking.
            intent = ControlIntent(
                source=Source.EYES,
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

        nx, ny = self._apply_calibration(features.gaze_x, features.gaze_y)
        sx = self._fx.update(nx, stamp)
        sy = self._fy.update(ny, stamp)

        turn = apply_deadzone(
            sx, self.cfg.deadzone_x, scaled_range(self.cfg.deadzone_x, 0.8, self.sensitivity))
        drive = apply_deadzone(
            sy, self.cfg.deadzone_y, scaled_range(self.cfg.deadzone_y, 0.8, self.sensitivity))

        intent = ControlIntent(
            source=Source.EYES,
            stamp=stamp,
            valid=True,
            stop=False,
            drive=drive,
            turn=turn,
            arm_x=0.0,
            arm_y=0.0,
            arm_z=0.0,
            grip=None,
            confirm=confirm,
            resume=False,
        )
        self._last_intent = intent
        return intent


class MediaPipeFaceTracker:
    """Thin wrapper over MediaPipe Tasks FaceLandmarker (VIDEO mode, with blendshapes).

    Stops with a clear FileNotFoundError if models/face_landmarker.task is not present.
    """

    def __init__(self, model_path: str | Path = DEFAULT_FACE_MODEL, *,
                 min_detection_conf: float = 0.5,
                 min_tracking_conf: float = 0.5) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"FaceLandmarker model not found at {model_path}. "
                "Eye tracking requires MediaPipe's face_landmarker.task (with blendshapes). "
                "Place it at that path; tasks will not download models automatically."
            )
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._cv2 = cv2
        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path),
                                     delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=min_detection_conf,
            min_face_presence_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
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

    def detect(self, frame_bgr: np.ndarray, stamp: float) -> EyeFeatures | None:
        rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        out = self._landmarker.detect_for_video(image, self._timestamp_ms(stamp))
        if not out.face_blendshapes:
            return None
        scores = {c.category_name: float(c.score) for c in out.face_blendshapes[0]}
        left_iris = right_iris = None
        if out.face_landmarks and len(out.face_landmarks[0]) > LEFT_IRIS_CENTER:
            lms = out.face_landmarks[0]
            r = lms[RIGHT_IRIS_CENTER]
            l = lms[LEFT_IRIS_CENTER]
            right_iris = (float(r.x), float(r.y))
            left_iris = (float(l.x), float(l.y))
        return features_from_blendshapes(scores, left_iris=left_iris, right_iris=right_iris)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "MediaPipeFaceTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
