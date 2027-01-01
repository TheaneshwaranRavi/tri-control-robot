"""One simulated depth sensor on a post that counts the canisters on the table and in the box.

It measures distances along a grid of rays and never reads the canisters' positions. It does know
where the arm is, like a real robot cell, so that it does not count the arm or what it holds. A zone
that the arm hides keeps its last count until it is visible again.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import mujoco as mj
import numpy as np

from .scene import BIN, BIN_FLOOR, BIN_HALF, CAN_HALF, CAN_RADIUS, SENSOR, TABLE_Z, TABLES

PERIOD = .2             # s between scans
CONFIRM = 2             # equal scans needed before a count changes
GRID = .016             # m between rays at the height of the canister tops
TOP = 2*CAN_HALF
DISC = np.pi*CAN_RADIUS**2 / GRID**2    # rays that hit one canister top


@dataclass(frozen=True)
class Counts:
    table: int = 0
    box: int = 0
    total: int = 0      # all canisters that went into a box
    boxes: int = 0      # boxes finished


class _Zone:
    def __init__(self, centre, half, surface):
        x, y = (np.arange(c-h+GRID/2, c+h, GRID) for c, h in zip(centre, half))
        self.centre, self.half = np.array(centre), np.array(half)
        self.shape, self.surface = (len(x), len(y)), surface
        aim = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
        self.rays = np.column_stack([aim, np.full(len(aim), surface+TOP)]) - SENSOR
        self.count, self._candidate, self._seen = 0, None, 0

    def measure(self, model, data):
        """Number of canisters, or None while the arm or something tall is in the way."""
        tip = data.site("tcp").xpos
        if tip[2] < self.surface+.24 and np.all(abs(tip[:2]-self.centre) < self.half+.07):
            return None     # the magnet, or a canister on it, is working in this zone
        n = len(self.rays)
        dist, geom = np.empty(n), np.empty(n, np.int32)
        mj.mj_multiRay(model, data, np.array(SENSOR, float), self.rays.ravel(), None, True, -1,
                       geom, dist, None, n, 10.)
        height = np.where(geom >= 0, SENSOR[2] + dist*self.rays[:, 2], 0.) - self.surface
        arm = model.body_rootid[model.geom_bodyid[geom]] == model.body("stand").id
        if np.any(height > TOP+.015) or np.any(arm & (geom >= 0)):
            return None
        found = (height > .083).reshape(self.shape)
        standing = (height > TOP-.01).reshape(self.shape)
        groups, labels, stats, _ = cv2.connectedComponentsWithStats(found.astype(np.uint8), connectivity=4)
        total = 0
        for i in range(1, groups):
            if stats[i, cv2.CC_STAT_AREA] >= .2*DISC:
                # Canisters that touch form one group, so divide by the size of one top.
                total += max(1, round(np.count_nonzero(standing & (labels == i))/DISC))
        return total

    def update(self, model, data):
        value = self.measure(model, data)
        if value is None:
            self._candidate = None
            return False
        self._seen = self._seen+1 if value == self._candidate else 1
        self._candidate = value
        if self._seen < CONFIRM or value == self.count:
            return False
        self.count = value
        return True


class CountingSensor:
    def __init__(self, model, data):
        self._model, self._data = model, data
        self._table = _Zone(TABLES[0][:2], TABLES[0][2:], TABLE_Z)
        self._box = _Zone(BIN, BIN_HALF, BIN_FLOOR)
        self._total = self._boxes = 0
        self.events: list[tuple[str, Counts]] = []
        self.restart("start")

    @property
    def counts(self) -> Counts:
        return Counts(self._table.count, self._box.count, self._total, self._boxes)

    def restart(self, event):
        """Look again at once, after the canisters were put back."""
        for zone in (self._table, self._box):
            zone.count, zone._candidate = zone.measure(self._model, self._data) or 0, None
        self._next = self._data.time + PERIOD
        self.events.append((event, self.counts))

    def box_finished(self):
        self._boxes += 1

    def update(self):
        if self._data.time < self._next:
            return
        self._next = self._data.time + PERIOD
        for zone, less, more in ((self._table, "taken from table", "added to table"),
                                 (self._box, "removed from box", "placed in box")):
            before = zone.count
            if zone.update(self._model, self._data):
                if zone is self._box:
                    self._total = max(0, self._total + zone.count - before)
                self.events.append((more if zone.count > before else less, self.counts))
