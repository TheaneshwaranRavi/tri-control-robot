"""Compares teaching the arm by hand with teaching it by joystick.

Run a session:  python -m tricontrol --study P01
Analyse:        python -m tricontrol.study
Only anonymous codes are stored. P00 is for trying it out and is never analysed.
"""
from __future__ import annotations

import csv
import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np

from .contracts import Source
from .sim.robot import LABELS

RESULTS = Path("runs/study/results.csv")
LIMIT = 120.        # s for one attempt
PAUSE = 2.5         # s to read the result
TARGETS = ("coral", "blue", "yellow")
FIELDS = ["participant", "order", "control", "kind", "trial", "target", "success",
          "seconds", "pickups", "stops", "path_m", "ease_1_to_7"]
NAMES = {Source.HAND: "hand", Source.PHONE: "joystick"}


def read(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class Study:
    """One practice and three timed attempts with each control, then a rating."""

    def __init__(self, participant: str, path: Path = RESULTS) -> None:
        if not re.fullmatch(r"P\d\d", participant):
            raise ValueError("use an anonymous code such as P01")
        if participant != "P00" and any(r["participant"] == participant for r in read(path)):
            raise ValueError(f"{participant} already has results; use the next code")
        self.participant, self.path = participant, path
        # Odd codes start with the hand, even codes with the joystick, so practice effects balance.
        order = [Source.HAND, Source.PHONE]
        if int(participant[1:]) % 2 == 0:
            order.reverse()
        self.order = "-".join(NAMES[s] for s in order)
        self._steps = []
        for source in order:
            self._steps += [(source, "practice", 0, "coral")]
            self._steps += [(source, "timed", i+1, t) for i, t in enumerate(TARGETS)]
            self._steps += [(source, "rating", 0, "")]
        self.phase, self._until, self._note = "next", 0., ""

    @property
    def done(self):
        return self.phase == "done"

    def allows(self, key: int) -> bool:
        """The study chooses the control, and nobody changes the settings during an attempt."""
        between = self.phase in ("ready", "done")
        return key in map(ord, " r") or between and key in map(ord, "c+=-_")

    def close(self) -> None:
        """Note an unfinished session, so that it is reported and not silently missing."""
        if not self.done:
            self._save((self._steps[0][0], "interrupted", *self._steps[0][2:]))
            self.phase = "done"

    def key(self, key: int) -> bool:
        """Takes the rating keys. Returns True if the key was used."""
        if self.phase != "rating" or not ord("1") <= key <= ord("7"):
            return False
        self._save(self._steps[0], ease=chr(key))
        self._steps.pop(0)
        self.phase = "next"
        return True

    def tick(self, now, sim, arbiter) -> str | None:
        """Call after every simulation step. Returns the text for the screen."""
        if self.phase in ("pause", "rating", "done") and not arbiter.stopped:
            arbiter.stop("between attempts")     # the arm only moves during an attempt
        if self.phase == "pause":
            if now < self._until:
                return self._note
            self.phase = "next"
        if self.phase == "next":
            if not self._steps:
                self.phase = "done"
            elif self._steps[0][1] == "rating":
                self.phase = "rating"
            else:
                self._prepare(sim, arbiter)
        if self.phase == "done":
            return "Finished. Thank you! Press Q"
        if self.phase == "rating":
            return f"How easy was the {NAMES[self._steps[0][0]]}? Keys 1 (hard) to 7 (easy)"
        source, kind, trial, target = self._steps[0]
        if self.phase == "ready":
            if arbiter.stopped:
                how = "Open hand still" if source is Source.HAND else "Press Resume"
                title = "Practice" if kind == "practice" else f"Attempt {trial} of {len(TARGETS)}"
                return f"{title}: {LABELS[target]} in the box. {how}"
            self.phase, self._start = "run", now
            self._pickups, self._stops = 0, arbiter.stops
            self._path, self._last, self._held = 0., None, None
        self._measure(sim)
        seconds = now - self._start
        sim.learned = False
        in_box = sim.in_box(target) and seconds <= LIMIT
        if in_box or seconds >= LIMIT:
            self._save(self._steps[0], success=int(in_box), seconds=round(seconds, 2) if in_box else LIMIT,
                       pickups=self._pickups, stops=arbiter.stops-self._stops, path_m=round(self._path, 3))
            self._steps.pop(0)
            self._note = f"Done in {seconds:.1f} s" if in_box else "Time is up. That is fine"
            self.phase, self._until = "pause", now + PAUSE
            arbiter.stop("attempt finished")
            return self._note
        return None

    def _prepare(self, sim, arbiter):
        source, _, _, target = self._steps[0]
        sim.target = target
        sim.reset()
        sim.learned = False
        arbiter.set_active(source)
        arbiter.stop("waiting to start")
        self.phase = "ready"

    def _measure(self, sim):
        state = sim.step(None, 0.)
        here = np.array(state.gripper_pos)
        if self._last is not None:
            self._path += float(np.linalg.norm(here-self._last))
        self._pickups += bool(state.holding and state.holding != self._held)
        self._last, self._held = here, state.holding

    def _save(self, step, ease="", **result):
        source, kind, trial, target = step
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        with self.path.open("a", newline="") as f:
            out = csv.DictWriter(f, FIELDS, restval="")
            if new:
                out.writeheader()
            out.writerow({"participant": self.participant, "order": self.order,
                          "control": NAMES[source], "kind": kind, "trial": trial, "target": target,
                          "ease_1_to_7": ease, **result})


def compare(a, b, rng):
    """Mean paired difference a-b, 95% bootstrap interval and sign-flip p value."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    means = d[rng.integers(0, n, (10000, n))].mean(1)
    signs = np.array(list(itertools.product((-1, 1), repeat=n))) if n <= 14 \
        else rng.choice((-1, 1), (20000, n))
    extreme = np.count_nonzero(abs((signs*d).mean(1)) >= abs(d.mean())-1e-12)
    # A sampled test counts the observed result too, so that p is never zero.
    p = extreme/len(signs) if n <= 14 else (extreme+1)/(len(signs)+1)
    return d.mean(), *np.percentile(means, [2.5, 97.5]), p


def _valid(rows) -> bool:
    """Exactly the expected attempts and ratings, with possible values."""
    try:
        timed = [r for r in rows if r["kind"] == "timed"]
        expected = {(c, i+1, t) for c in NAMES.values() for i, t in enumerate(TARGETS)}
        if len(timed) != len(expected) or {(r["control"], int(r["trial"]), r["target"]) for r in timed} != expected:
            return False
        for r in timed:
            seconds, success = float(r["seconds"]), int(r["success"])
            if success not in (0, 1) or not 0 < seconds <= LIMIT or not success and seconds != LIMIT:
                return False
            if not all(math.isfinite(float(r[k])) for k in ("pickups", "stops", "path_m")):
                return False
        ratings = [r for r in rows if r["kind"] == "rating"]
        return (sorted(r["control"] for r in ratings) == sorted(NAMES.values())
                and all(int(r["ease_1_to_7"]) in range(1, 8) for r in ratings))
    except (KeyError, TypeError, ValueError):
        return False


def people(rows) -> tuple[dict, dict]:
    """(complete, left out): code -> rows. The pilot is in neither."""
    found = {}
    for r in rows:
        if r["participant"] != "P00":
            found.setdefault(r["participant"], []).append(r)
    found = dict(sorted(found.items()))
    complete = {p: v for p, v in found.items() if _valid(v)}
    return complete, {p: v for p, v in found.items() if p not in complete}


def values(rows, control, kind, field) -> list[float]:
    return [float(r[field]) for r in rows if r["control"] == control and r["kind"] == kind]


def analyse(rows) -> str:
    complete, left_out = people(rows)
    def hand_first(group):
        return [p for p, v in group.items() if v[0]["order"].startswith("hand")]
    lines = [f"Complete participants: {len(complete)}"]
    if left_out:
        n = len(hand_first(left_out))
        lines.append(f"Left out, not finished or not valid: {', '.join(left_out)} "
                     f"(hand first {n}, joystick first {len(left_out)-n})")
    if not complete:
        return "\n".join(lines + ["No results to compare yet."])
    first = hand_first(complete)
    lines.append(f"Started with the hand: {len(first)}, with the joystick: {len(complete)-len(first)}")
    gaps = {p: np.mean(values(v, "hand", "timed", "seconds")) - np.mean(values(v, "joystick", "timed", "seconds"))
            for p, v in complete.items()}
    for name, group in (("hand", first), ("joystick", [p for p in complete if p not in first])):
        if group:
            lines.append(f"Difference in time, {name} first: {np.mean([gaps[p] for p in group]):+.2f} s")
    balanced = abs(2*len(first)-len(complete)) <= 1
    if not balanced:
        lines.append("WARNING: the order is not balanced. Practice can look like a difference, so no test is shown.")
    test = balanced and len(complete) >= 6
    lines += ["", f"{'Average per person':28}{'hand':>9}{'joystick':>10}{'difference':>12}"
              + ("   95% interval          p" if test else "")]
    rng = np.random.default_rng(0)
    for title, kind, field, scale in (("Time (s, failure = 120)", "timed", "seconds", 1), ("Success (%)", "timed", "success", 100),
                                      ("Pick-ups needed", "timed", "pickups", 1), ("Stops", "timed", "stops", 1),
                                      ("Magnet path (m)", "timed", "path_m", 1), ("Ease (1 to 7)", "rating", "ease_1_to_7", 1)):
        hand, stick = ([scale*np.mean(values(v, c, kind, field)) for v in complete.values()] for c in NAMES.values())
        line = f"{title:28}{np.mean(hand):9.2f}{np.mean(stick):10.2f}{np.mean(hand)-np.mean(stick):12.2f}"
        if test:
            _, low, high, p = compare(hand, stick, rng)
            line += f"   {low:7.2f} to {high:6.2f}  " + ("<.001" if p < .001 else f"{p:.3f}")
        lines.append(line)
    lines.append("")
    if len(complete) < 6:
        lines.append("Fewer than 6 people: averages only. This is too few for a conclusion.")
    elif test:
        lines.append("Time is the main result; the others are extra. The test assumes that differences are spread evenly\n"
                     "around their centre, and the interval is rough for a small group. Look at the chart as well.")
    failed = np.mean([1-int(r["success"]) for v in complete.values() for r in v if r["kind"] == "timed"])
    if failed >= .2:
        lines.append(f"{failed:.0%} of the attempts failed and count as {LIMIT:g} s, so average times are too low. "
                     "Report success first.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(analyse(read(Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS)))
