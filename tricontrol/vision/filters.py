"""Time-stamped signal filters (no wall-clock calls; all timing uses passed stamps)."""
from __future__ import annotations

import math


def _smoothing_factor(dt: float, cutoff_hz: float) -> float:
    r = 2.0 * math.pi * cutoff_hz * dt
    return r / (r + 1.0)


def apply_deadzone(value: float, deadzone: float, full_scale: float = 1.0) -> float:
    """Apply a symmetric dead zone with smooth linear ramp to [-1, 1]."""
    if not math.isfinite(value):
        return 0.0
    if full_scale <= deadzone:
        raise ValueError("full_scale must be greater than deadzone")
    mag = abs(value)
    if mag <= deadzone:
        return 0.0
    scaled = (mag - deadzone) / (full_scale - deadzone)
    return math.copysign(min(1.0, scaled), value)


def scaled_range(deadzone: float, full_scale: float, sensitivity: float) -> float:
    """Full-scale offset after applying a sensitivity multiplier; the dead zone stays."""
    return deadzone + (full_scale - deadzone) / sensitivity


class OneEuroFilter:
    """1D One Euro filter driven exclusively by caller-supplied timestamps.

    Out-of-order or duplicate stamps (stamp <= last_stamp) are ignored and leave
    internal state untouched, returning the previous filtered value.
    """

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04,
                 d_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0.0 or d_cutoff <= 0.0 or beta < 0.0:
            raise ValueError("min_cutoff and d_cutoff must be > 0, beta must be >= 0")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._last_stamp: float | None = None
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0

    def reset(self) -> None:
        self._last_stamp = None
        self._x_prev = None
        self._dx_prev = 0.0

    @property
    def last_value(self) -> float | None:
        return self._x_prev

    def update(self, value: float, stamp: float) -> float:
        value = float(value)
        stamp = float(stamp)
        if not math.isfinite(value) or not math.isfinite(stamp):
            return 0.0 if self._x_prev is None else self._x_prev
        if self._x_prev is None or self._last_stamp is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._last_stamp = stamp
            return value
        dt = stamp - self._last_stamp
        if dt <= 0.0:
            return self._x_prev

        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (value - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._last_stamp = stamp
        return x_hat
