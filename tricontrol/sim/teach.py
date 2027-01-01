"""Learns one carrying movement and fits it to other canisters and places in the box.

A path is a list of (turn, distance, height) points about the stand, from the moment the
magnet takes a canister until it lets go.
"""
from __future__ import annotations

import json

import numpy as np

POINTS = 60
SPACING = .005      # m between recorded points, so standing still records nothing
NEAR = .04          # m; coming back this close to an earlier point cuts out the loop


def _metres(path):
    return np.column_stack([path[:, 1]*np.cos(path[:, 0]), path[:, 1]*np.sin(path[:, 0]), path[:, 2]])


def tidy(points):
    """Remove pauses, loops and shaking, and space the points evenly."""
    path = np.asarray(points, float)
    xyz, keep, i = _metres(path), [0], 0
    while i < len(path)-1:
        close = np.flatnonzero(np.linalg.norm(xyz[i+1:]-xyz[i], axis=1) < NEAR)
        # Skip to the last time the magnet was near this point.
        i = i+1+close[-1] if len(close) else i+1
        keep.append(i)
    path = path[keep]
    for window in (None, 9):
        xyz = _metres(path)
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
        if along[-1] < .05:
            raise ValueError("the movement is too short")
        at = np.linspace(0, along[-1], POINTS)
        path = np.column_stack([np.interp(at, along, column) for column in path.T])
        if window:
            # Mirror the ends so that smoothing keeps the first and last point.
            pad = window//2
            full = np.vstack([2*path[0]-path[pad:0:-1], path, 2*path[-1]-path[-2:-pad-2:-1]])
            path = np.column_stack([np.convolve(c, np.ones(window)/window, "valid") for c in full.T])
    return path


def fit(path, start, goal, carry, low, high):
    """The learned path, moved to begin at `start` and end at `goal`, never below `carry`."""
    s = np.linspace(0, 1, len(path))[:, None]
    out = path + (1-s)*(start-path[0]) + s*(goal-path[-1])
    ends = np.clip(np.minimum(s, 1-s)[:, 0]/.15, 0, 1)
    out[:, 2] = carry + np.maximum(path[:, 2]-carry, 0)*ends
    return np.clip(out, low, high)


class Teacher:
    """Watches manual control. `path` is the last movement that ended with a canister in the box."""

    def __init__(self):
        self.path: np.ndarray | None = None
        self.forget()

    def forget(self):
        """Drop an unfinished recording; a learned movement stays."""
        self._points: list | None = None
        self._name = self._released = None

    @property
    def recording(self):
        return self._points is not None and self._released is None

    def observe(self, time, holding, was_holding, point, in_box):
        """Call after each step. Returns True when a new movement has been learned."""
        if holding and holding != was_holding:
            self._points, self._name, self._released = [point], holding, None
        elif self._points is None:
            return False
        elif holding:
            if np.linalg.norm(np.diff(_metres(np.array([self._points[-1], point])), axis=0)) >= SPACING:
                self._points.append(point)
        elif self._released is None:
            self._points.append(point)
            self._released = time
        elif in_box(self._name):
            points = self._points
            self.forget()
            try:
                self.path = tidy(points)
            except ValueError:
                return False
            return True
        elif time - self._released > 3:
            self.forget()       # it missed the box
        return False

    def save(self, file):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps({"turn_distance_height": self.path.round(4).tolist()}))

    def load(self, file, low, high):
        """Ignores a missing, damaged or impossible file."""
        try:
            path = np.array(json.loads(file.read_text())["turn_distance_height"], float)
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if path.shape != (POINTS, 3) or not np.all((path >= low-.01) & (path <= high+.01)):
            return False
        self.path = path
        return True
