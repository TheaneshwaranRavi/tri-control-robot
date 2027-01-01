"""Threaded webcam capture keeping only the newest frame with a monotonic timestamp.

Importing this module never imports OpenCV hardware access or opens a camera.
Captured frames are never mirrored; mirroring is strictly a display concern so that
handedness and left/right gaze directions stay physically correct.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


class FrameReader(Protocol):
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def release(self) -> None: ...


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened, fails mid-stream, or hangs on stop."""


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    frame_id: int
    stamp: float  # time.monotonic() seconds at capture


@dataclass(frozen=True)
class CaptureStats:
    captured: int
    delivered: int
    overwritten: int
    pending: int


def open_camera(index: int = 0, width: int = 640, height: int = 480,
                fps: int = 30) -> FrameReader:
    """Open a local camera by index. Only called explicitly, never at import time."""
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError(f"camera index must be a non-negative int, got {index!r}")
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("width, height, and fps must be positive")
    import cv2

    backend = cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        raise CameraError(
            f"Could not open camera index {index}. On macOS, grant camera access in "
            "System Settings > Privacy & Security > Camera."
        )
    return cap


class CameraCapture:
    """Background-thread capture keeping only the newest frame.

    Pass ``reader`` to inject a fake reader for tests without touching a webcam.
    Otherwise pass ``camera_index`` and the real camera is opened only on ``start()``.
    """

    def __init__(self, camera_index: int = 0, *, width: int = 640, height: int = 480,
                 fps: int = 30, reader: FrameReader | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 stop_timeout: float = 2.0,
                 read_grace: float | None = None) -> None:
        if reader is None and (
            not isinstance(camera_index, int) or isinstance(camera_index, bool) or camera_index < 0
        ):
            raise ValueError(f"camera_index must be a non-negative int, got {camera_index!r}")
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self._reader = reader
        self._owns_reader = reader is None
        self._clock = clock
        self._stop_timeout = stop_timeout
        # Webcams return empty reads while starting or after a hiccup, so retry for a while.
        # An injected reader (tests, files) ends at its first empty read.
        self._read_grace = (5.0 if reader is None else 0.0) if read_grace is None else read_grace

        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._frame: CameraFrame | None = None
        self._last_delivered_id = -1
        self._captured = 0
        self._delivered = 0
        self._overwritten = 0
        self._ended = False
        self._error: BaseException | None = None
        self._released = False
        self._thread: threading.Thread | None = None

    def start(self) -> "CameraCapture":
        if self._thread is not None:
            raise RuntimeError("CameraCapture already started")
        if self._reader is None:
            self._reader = open_camera(self.camera_index, self.width, self.height, self.fps)
        self._stop.clear()
        self._ended = False
        self._released = False
        self._thread = threading.Thread(target=self._run, name="tricontrol-camera", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the reader thread and release the reader cleanly (idempotent)."""
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(self._stop_timeout)
            if self._thread.is_alive():
                raise CameraError(
                    f"Camera thread did not stop within {self._stop_timeout:.1f} s"
                )
            self._thread = None
        if self._reader is not None and not self._released:
            self._released = True
            self._reader.release()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "CameraCapture":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def latest(self, timeout: float = 0.5) -> CameraFrame | None:
        """Return the newest unread frame, or None on timeout / end / stop."""
        deadline = self._clock() + max(0.0, timeout)
        with self._cond:
            while self._frame is None or self._frame.frame_id == self._last_delivered_id:
                if self._error is not None:
                    raise CameraError(f"Camera source failed: {self._error!r}") from self._error
                if self._ended or self._stop.is_set():
                    return None
                remaining = deadline - self._clock()
                if remaining <= 0.0:
                    return None
                self._cond.wait(remaining)
            self._last_delivered_id = self._frame.frame_id
            self._delivered += 1
            return self._frame

    def stats(self) -> CaptureStats:
        with self._cond:
            pending = int(
                self._frame is not None and self._frame.frame_id != self._last_delivered_id
            )
            return CaptureStats(
                captured=self._captured,
                delivered=self._delivered,
                overwritten=self._overwritten,
                pending=pending,
            )

    @property
    def ended(self) -> bool:
        return self._ended

    @property
    def error(self) -> BaseException | None:
        return self._error

    def _run(self) -> None:
        assert self._reader is not None
        try:
            last_good = time.monotonic()
            while not self._stop.is_set():
                ok, image = self._reader.read()
                if self._stop.is_set():
                    return
                if not ok or image is None:
                    if time.monotonic() - last_good >= self._read_grace:
                        return
                    self._stop.wait(0.03)
                    continue
                last_good = time.monotonic()
                stamp = float(self._clock())
                with self._cond:
                    if self._frame is not None and self._frame.frame_id != self._last_delivered_id:
                        self._overwritten += 1
                    frame_id = self._captured
                    self._frame = CameraFrame(image=image, frame_id=frame_id, stamp=stamp)
                    self._captured += 1
                    self._cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - surfaced via latest()
            with self._cond:
                self._error = exc
        finally:
            with self._cond:
                self._ended = True
                self._cond.notify_all()
