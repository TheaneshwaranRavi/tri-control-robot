"""Plot the paired study results with python -m tricontrol.study_chart [results.csv] [out.png]."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .study import LIMIT, NAMES, RESULTS, TARGETS, people, read, values

CONTROLS = tuple(NAMES.values())
INK, MUTED, GRID = (59, 41, 20), (110, 89, 68), (232, 226, 218)
COLORS = ((134, 117, 0), (180, 77, 95))  # Hand, joystick (BGR)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def paired_results(rows):
    """Return one pair of mean times and one pair of success counts per person."""
    complete, _ = people(rows)
    times = [[np.mean(values(v, c, "timed", "seconds")) for c in CONTROLS] for v in complete.values()]
    successes = [[int(sum(values(v, c, "timed", "success"))) for c in CONTROLS] for v in complete.values()]
    return np.array(times), np.array(successes)


def chart(times, successes, example=False):
    """Draw a paired time plot and success bars on a 1600 x 900 BGR canvas."""
    img = np.full((900, 1600, 3), 255, np.uint8)
    n = len(times)

    def label(value, x, y, size=.9, color=INK, align="left", weight=2):
        width = cv2.getTextSize(value, FONT, size, weight)[0][0]
        if align == "center":
            x -= width // 2
        elif align == "right":
            x -= width
        cv2.putText(img, value, (x, y), FONT, size, color, weight, cv2.LINE_AA)

    def diamond(x, y):
        points = np.array([(x, y-14), (x+14, y), (x, y+14), (x-14, y)], np.int32)
        cv2.fillConvexPoly(img, points, INK, cv2.LINE_AA)

    label(f"Time to put a canister in the box ({n} {'person' if n == 1 else 'people'})",
          60, 75, 1.45, weight=3)
    if example:
        label("EXAMPLE DATA", 1540, 74, .95, (26, 77, 175), "right", 3)
    label(f"Each line joins one person's averages over {len(TARGETS)} timed attempts per control.",
          60, 132, .93, MUTED)
    cv2.line(img, (60, 171), (1540, 171), GRID, 2)

    label("Mean time (seconds)", 60, 235, 1.06, weight=3)
    diamond(737, 225)
    label("Group mean", 766, 235)

    def height(seconds):
        return 715 - round(420 * seconds / LIMIT)

    for seconds in range(0, int(LIMIT)+1, 20):
        y = height(seconds)
        label(str(seconds), 127, y+9, .85, MUTED, "right")
        cv2.line(img, (147, y), (995, y), GRID, 2)

    xs = (365, 782)
    for hand, stick in times:
        cv2.line(img, (xs[0], height(hand)), (xs[1], height(stick)), (178, 163, 145), 3, cv2.LINE_AA)
    for i, (x, control, color) in enumerate(zip(xs, CONTROLS, COLORS)):
        for seconds in times[:, i]:
            cv2.circle(img, (x, height(seconds)), 8, color, -1, cv2.LINE_AA)
        # Offset means horizontally so even a single person's points remain visible.
        mean = times[:, i].mean()
        dx = -36 if i == 0 else 36
        diamond(x+dx, height(mean))
        label(f"{mean:.1f} s", x+2*dx, height(mean)+10, .96,
              align="right" if i == 0 else "left", weight=3)
        label(control.title(), x, 776, 1.05, color, "center", 3)

    cv2.line(img, (1040, 211), (1040, 780), GRID, 2)
    label("Success rate", 1100, 235, 1.06, weight=3)
    total = n * len(TARGETS)
    for control, color, count, y in zip(CONTROLS, COLORS, successes.sum(axis=0), (366, 598)):
        rate = count / total
        label(control.title(), 1100, y, 1.05, color, weight=3)
        label(f"{rate:.1%}", 1540, y, 1.05, align="right", weight=3)
        cv2.rectangle(img, (1100, y+28), (1540, y+66), GRID, -1)
        img[y+28:y+67, 1100:1100+round(441*rate)] = color
        label(f"{count} of {total} attempts", 1100, y+111, .88, MUTED)

    img[815:] = (248, 245, 241)
    label(f"Failed attempts count as {LIMIT:g} seconds.", 60, 868)
    if n < 6:
        label("Too few people for a conclusion", 1540, 868, .96, (19, 70, 165), "right", 3)
    return img


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chart completed hand and joystick sessions.")
    parser.add_argument("results", type=Path, nargs="?", default=RESULTS)
    parser.add_argument("output", type=Path, nargs="?", default=RESULTS.with_suffix(".png"))
    parser.add_argument("--example", action="store_true", help="mark synthetic data as EXAMPLE DATA")
    args = parser.parse_args(argv)
    times, successes = paired_results(read(args.results))
    if not len(times):
        print("No complete participants. No chart was written.")
        return 1
    if args.output.suffix.lower() != ".png":
        parser.error("output must be a PNG file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), chart(times, successes, args.example)):
        print(f"Could not write {args.output}")
        return 1
    print(f"Chart saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
