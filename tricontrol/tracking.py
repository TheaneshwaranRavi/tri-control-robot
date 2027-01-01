"""Runs camera and trackers in a worker thread and publishes the newest intents."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from .contracts import ControlIntent, Source
from .vision.camera import CameraCapture
from .vision.eyes import EyeController, MediaPipeFaceTracker
from .vision.hand import HandController, MediaPipeHandTracker
from .vision.training import HandTrainer
from .vision.overlay import canvas, draw

EYE_STEPS = (("centre", "Look at the screen centre"), ("left", "Look LEFT"), ("right", "Look RIGHT"),
             ("up", "Look UP"), ("down", "Look DOWN"))
SETTLE, SAMPLE = 1.0, 1.0


@dataclass(frozen=True)
class Snapshot:
    hand: ControlIntent | None
    eyes: ControlIntent | None
    picture: np.ndarray
    message: str | None
    calibrating: bool
    fps: float


class Tracking:
    """The hand is always tracked, so a fist can stop any mode. Eyes only run in eye mode."""

    def __init__(self, camera_index: int = 0, show_camera: bool = False) -> None:
        self._camera = CameraCapture(camera_index)
        self._show_camera = show_camera
        self._active = Source.HAND
        self._skip = self._recentre = self._rearm = False
        self._eye_ok = False
        self._calibrate: Source | None = None
        self._sensitivity = 1.0
        self._lock = threading.Lock()
        self._snap = Snapshot(None, None, canvas(), "Starting camera", False, 0.0)
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._guard, name="tracking", daemon=True)

    def start(self) -> None:
        self._camera.start()
        self._thread.start()

    def close(self) -> None:
        self._quit.set()
        if self._thread.is_alive():
            self._thread.join(5)
        self._camera.stop()

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snap

    def set_active(self, source: Source) -> None:
        self._active = source

    def recentre_hand(self) -> None:
        """Control starts from wherever the hand is now."""
        self._recentre = True

    def rearm_hand(self) -> None:
        self._rearm = True

    def skip_training(self) -> None:
        self._skip = True

    def calibrate(self, source: Source) -> None:
        self._calibrate = source

    def adjust_sensitivity(self, factor: float) -> None:
        self._sensitivity = min(3.0, max(0.4, self._sensitivity * factor))

    def _put(self, **kw) -> None:
        with self._lock:
            self._snap = Snapshot(**kw)

    def _guard(self) -> None:
        try:
            self._run()
        except Exception as exc:  # shown to the user; stale intents then stop the robot
            self._put(hand=None, eyes=None, picture=canvas(), message=f"Tracking failed: {exc}",
                      calibrating=False, fps=0.0)

    def _run(self) -> None:
        hands, hand, eye = MediaPipeHandTracker(), HandController(), EyeController()
        faces = None
        job: Source | None = None
        job_start, samples, calibrated = 0.0, {}, False
        trainer, trained = HandTrainer(), False
        note, note_until = None, 0.0
        previous, fps = None, 0.0
        try:
            while not self._quit.is_set():
                frame = self._camera.latest(0.5)
                if frame is None:
                    if self._camera.ended:
                        raise RuntimeError("the camera stopped")
                    continue
                now = frame.stamp
                if previous is not None and now > previous:
                    fps += .1 * (1 / (now - previous) - fps)
                previous = now

                active, face_error = self._active, None
                eyes_on = active is Source.EYES
                if eyes_on and faces is None:
                    try:
                        faces = MediaPipeFaceTracker()
                    except FileNotFoundError:
                        face_error = "Eye model missing: see README"
                sensitivity = self._sensitivity
                if sensitivity != hand.sensitivity:
                    hand.sensitivity = eye.sensitivity = sensitivity
                    note, note_until = f"Sensitivity {sensitivity:.0%}", now + 1.5
                request, self._calibrate = self._calibrate, None
                if eyes_on and faces and not calibrated and job is None and request is None:
                    request = Source.EYES
                if active is Source.HAND and not trained and job is None:
                    request = Source.HAND
                if request is not None and (request is not Source.EYES or faces):
                    job, job_start, samples = request, now, {}
                    if job is Source.HAND:
                        trainer, self._skip = HandTrainer(), False
                if job is not None and job is not active:
                    job = None

                seen = hands.detect(frame.image, now)
                landmarks = seen.landmarks if seen else None
                world = seen.world if seen else None
                hand_intent = hand.update(landmarks, seen.handedness if seen else None, now, world)
                features = faces.detect(frame.image, now) if eyes_on and faces else None
                eye_intent = eye.update(features, now) if eyes_on and faces else None
                message = face_error
                if self._rearm:
                    self._rearm = False
                    hand.rearm()
                if self._recentre:
                    self._recentre = False
                    hand.recentre()

                if job is Source.HAND:
                    message = trainer.update(landmarks, world, now)
                    if trainer.done or self._skip:
                        hand.apply(trainer.profile())
                        trained, job = True, None
                        note = "Training done" if "open" in trainer.results else "Not trained, press C to retry"
                        note_until = now + 2.5
                        print(f"Hand settings: {hand.cfg}", flush=True)
                        if trainer.missed:
                            print("Not learned, using defaults: " + ", ".join(trainer.missed), flush=True)
                elif job is Source.EYES:
                    elapsed = now - job_start
                    index = int(elapsed // (SETTLE + SAMPLE))
                    if index < len(EYE_STEPS):
                        name, message = EYE_STEPS[index]
                        if elapsed % (SETTLE + SAMPLE) >= SETTLE and features is not None:
                            samples.setdefault(name, []).append(features)
                    else:
                        try:
                            eye.calibrate(samples)
                            note = "Calibration done"
                        except ValueError as exc:
                            note = "Calibration failed, press C to retry"
                            print(f"Calibration: {exc}")
                        # One automatic attempt; C retries. Uncalibrated eyes stay unusable.
                        calibrated = True
                        self._eye_ok = self._eye_ok or note == "Calibration done"
                        note_until, job = now + 2.5, None
                if message is None and now < note_until:
                    message = note
                if eye_intent is not None and not self._eye_ok:
                    eye_intent = ControlIntent(Source.EYES, now, valid=False)

                picture = draw(frame.image if self._show_camera else canvas(), landmarks=landmarks,
                               eyes=features,
                               gaze=(eye_intent.turn, eye_intent.drive) if eye_intent else None,
                               blink=eye.blink_progress if eyes_on else 0,
                               stop=hand_intent.stop)
                self._put(hand=hand_intent, eyes=eye_intent, picture=picture, message=message,
                          calibrating=job is not None, fps=fps)
        finally:
            hands.close()
            if faces:
                faces.close()
