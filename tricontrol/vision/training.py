"""Guided hand training: learns one person's centre, reach, pinch and fist before control starts.

Pure logic: no clock and no camera. Every step has a time limit, so training cannot get stuck;
a step that was not performed keeps the default setting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .hand import HandConfig, finger_ratios, hand_scale, palm_center, pinch_ratio, to_shape

SETTLE_S, LIMIT_S, SAMPLES = 0.8, 8.0, 12
MIN_MOVE = 0.07       # fraction of the picture
MIN_PUSH = 0.18       # fraction of the neutral hand size
MAX_OPEN_SIZE = 0.30  # palm length over picture height; closer hands leave the picture when moving
OPEN_LIMIT_S = 20.0

STEPS = (("open", "Hold an OPEN hand in the middle"), ("left", "Move your hand LEFT"),
         ("right", "Move your hand RIGHT"), ("up", "Move your hand UP"), ("down", "Move your hand DOWN"),
         ("near", "Move CLOSER to the camera"), ("far", "Move BACK from the camera"),
         ("pinch", "PINCH thumb and finger"), ("fist", "Make a FIST"))


@dataclass(frozen=True)
class Sample:
    x: float
    y: float
    size: float
    most_extended: float   # of the four fingers
    least_extended: float
    pinch: float


def measure(landmarks, world, aspect: float) -> Sample:
    xy = np.asarray(landmarks, dtype=float)[:, :2]
    flat = xy * (aspect, 1.0)
    shape = to_shape(flat, world)
    ratios = finger_ratios(shape)
    return Sample(*palm_center(xy), hand_scale(flat, world), max(ratios), min(ratios), pinch_ratio(shape))


class HandTrainer:
    def __init__(self, config: HandConfig | None = None) -> None:
        self.base = config or HandConfig()
        self.index = 0
        self.results: dict[str, Sample] = {}
        self._good: list[Sample] = []
        self._start: float | None = None
        self._visible = 0.0
        self._last: float | None = None

    @property
    def done(self) -> bool:
        return self.index >= len(STEPS)

    @property
    def missed(self) -> list[str]:
        return [name for name, _ in STEPS[:self.index] if name not in self.results]

    def _accept(self, name: str, s: Sample) -> bool:
        centre = self.results.get("open")
        if name == "open":
            return (.3 <= s.x <= .7 and .25 <= s.y <= .75 and s.least_extended >= 1.05
                    and s.size <= MAX_OPEN_SIZE)
        if centre is None:
            return name == "fist" and s.most_extended < .9
        return {"left": s.x - centre.x >= MIN_MOVE, "right": centre.x - s.x >= MIN_MOVE,
                "up": centre.y - s.y >= MIN_MOVE, "down": s.y - centre.y >= MIN_MOVE,
                "near": s.size >= centre.size * (1 + MIN_PUSH), "far": s.size <= centre.size * (1 - MIN_PUSH),
                "pinch": s.pinch <= .6 * centre.pinch and s.most_extended > .9,
                "fist": s.most_extended <= .75 * centre.least_extended}[name]

    def update(self, landmarks, world, stamp: float) -> str:
        """Process one frame and return the instruction to show."""
        if self.done:
            return ""
        dt = 0.0 if self._last is None else max(0.0, stamp - self._last)
        self._last = stamp
        if self._start is None:
            self._start = stamp
        name, prompt = STEPS[self.index]
        label = f"{self.index + 1}/{len(STEPS)}  {prompt}"
        if landmarks is None:
            return f"{self.index + 1}/{len(STEPS)}  Show your hand"
        self._visible += min(dt, 0.1)
        if stamp - self._start >= SETTLE_S:
            sample = measure(landmarks, world, self.base.aspect)
            if self._accept(name, sample):
                self._good.append(sample)
            elif name == "open" and sample.size > MAX_OPEN_SIZE:
                label = "1/9  Too close, move your hand BACK"
            elif name in ("left", "right", "up", "down", "near", "far"):
                label += " more"
        if len(self._good) >= SAMPLES:
            fields = zip(*(tuple(vars(s).values()) for s in self._good))
            self.results[name] = Sample(*(float(np.median(f)) for f in fields))
            self._next()
        elif self._visible >= (OPEN_LIMIT_S if name == "open" else LIMIT_S):
            self._next()
            if name == "open":     # nothing else can be measured without the neutral hand
                self.index = len(STEPS)
        return label

    def _next(self) -> None:
        self.index += 1
        self._good, self._start, self._visible = [], None, 0.0

    def profile(self) -> HandConfig:
        """Personal settings. Anything not learned keeps its default."""
        r, base = self.results, self.base
        if "open" not in r:
            return base
        o = r["open"]

        def reach(name: str, axis: str) -> float:
            if name not in r:
                return base.xy_range
            return float(np.clip(.7 * abs(getattr(r[name], axis) - getattr(o, axis)), .06, base.xy_range))

        def push(name: str) -> float:
            if name not in r:
                return base.size_range
            return float(np.clip(.8 * abs(math.log(r[name].size / o.size)), .22, base.size_range))

        out = dict(center_x=o.x, center_y=o.y, center_size=o.size,
                   range_left=reach("left", "x"), range_right=reach("right", "x"),
                   range_up=reach("up", "y"), range_down=reach("down", "y"),
                   range_near=push("near"), range_far=push("far"))
        if "fist" in r:
            fist = r["fist"].most_extended
            other = min([o.least_extended] + ([r["pinch"].most_extended] if "pinch" in r else []))
            if other - fist > .1:
                out["fist_curl_ratio"] = min(1.0, fist + .4 * (other - fist))
                out["open_extend_ratio"] = float(np.clip(
                    o.least_extended - .35 * (o.least_extended - fist),
                    out["fist_curl_ratio"] + .02, max(base.open_extend_ratio, out["fist_curl_ratio"] + .02)))
        if "pinch" in r:
            p = r["pinch"].pinch
            out["pinch_close_ratio"] = p + .3 * (o.pinch - p)
            out["pinch_open_ratio"] = p + .5 * (o.pinch - p)
        return replace(base, **out)
