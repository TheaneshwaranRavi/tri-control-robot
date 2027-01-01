import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tricontrol import study_chart
from tricontrol.study import FIELDS, LIMIT, TARGETS, analyse, read


def session(code, hand=(10, 20, None), joystick=(30, 40, 50)):
    rows = []
    for control, times in (("hand", hand), ("joystick", joystick)):
        common = dict(participant=code, control=control, order="hand-joystick")
        rows.append(dict(**common, kind="practice", seconds=1, success=1))
        for i, (target, seconds) in enumerate(zip(TARGETS, times), 1):
            rows.append(dict(**common, kind="timed", trial=i, target=target,
                             seconds=LIMIT if seconds is None else seconds, success=int(seconds is not None),
                             pickups=1, stops=0, path_m=1))
        rows.append(dict(**common, kind="rating", ease_1_to_7=5))
    return rows


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_pairs_match_analysis_and_count_failures(tmp_path):
    path = tmp_path / "example.csv"
    extra = session("P05")
    missing = session("P06")
    del missing[1]
    write_rows(path, session("P02", (12, 12, 12), (None, None, None)) + session("P00")
               + session("P01") + session("P03")[:-1] + extra + [extra[1]] + missing)
    rows = read(path)
    times, successes = study_chart.paired_results(rows)
    np.testing.assert_allclose(times, [[50, 40], [12, 120]])
    np.testing.assert_array_equal(successes, [[2, 3], [3, 0]])
    report = analyse(rows)
    assert f"Complete participants: {len(times)}" in report
    for name, pair in [("Time", times.mean(axis=0)), ("Success", successes.mean(axis=0)*100/3)]:
        line = next(line for line in report.splitlines() if line.startswith(name))
        assert f"{pair[0]:9.2f}{pair[1]:10.2f}" in line


def test_empty_cli(tmp_path):
    path, out = tmp_path / "example.csv", tmp_path / "chart.png"
    write_rows(path, session("P00") + session("P01")[:-1])
    result = subprocess.run([sys.executable, "-m", "tricontrol.study_chart", str(path), str(out)],
                            text=True, capture_output=True)
    assert result.returncode == 1
    assert "No complete participants" in result.stdout
    assert not out.exists()


def test_missing_default_input_does_not_create_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert study_chart.main([]) == 1
    assert not Path("runs").exists()


def test_chart_connects_each_pair_and_marks_both_means(monkeypatch):
    lines, means = [], []
    line, diamond = cv2.line, cv2.fillConvexPoly

    def record_line(image, start, end, *args):
        if start[0] != end[0] and start[1] != end[1]:
            lines.append((start[1], end[1]))
        return line(image, start, end, *args)

    def record_diamond(image, points, *args):
        means.append(points[:, 1].mean())
        return diamond(image, points, *args)

    monkeypatch.setattr(cv2, "line", record_line)
    monkeypatch.setattr(cv2, "fillConvexPoly", record_diamond)
    study_chart.chart(np.array([[20, 80], [100, 20]]), np.array([[3, 2], [2, 3]]), example=True)
    assert len(lines) == 2
    assert lines[0][0] > lines[0][1] and lines[1][0] < lines[1][1]
    np.testing.assert_allclose(means[-2:], np.mean(lines, axis=0), atol=1)


@pytest.mark.parametrize("n", [1, 5, 6])
def test_png_labels_and_warning(tmp_path, monkeypatch, n):
    path, out = tmp_path / "example.csv", tmp_path / "chart.png"
    write_rows(path, [row for i in range(1, n+1) for row in session(f"P{i:02}")])
    labels = []
    put_text = cv2.putText

    def record_label(image, text, *args):
        labels.append(text)
        return put_text(image, text, *args)

    monkeypatch.setattr(cv2, "putText", record_label)
    assert study_chart.main([str(path), str(out), "--example"]) == 0
    assert cv2.imread(str(out)).shape == (900, 1600, 3)
    assert any(f"{n} {'person' if n == 1 else 'people'}" in label for label in labels)
    assert {"EXAMPLE DATA", "Group mean", "50.0 s", "40.0 s", "66.7%", "100.0%"} <= set(labels)
    assert ("Too few people for a conclusion" in labels) == (n < 6)
