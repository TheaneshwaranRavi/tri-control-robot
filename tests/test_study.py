import itertools

import numpy as np
import pytest

from tricontrol.app import main
from tricontrol.arbiter import Arbiter
from tricontrol.contracts import Source
from tricontrol.sim.robot import RobotSim
from tricontrol.sim.scene import BIN, BIN_FLOOR, CAN_HALF
from tricontrol.study import LIMIT, TARGETS, Study, analyse, compare, people, read


def deliver(sim, name):
    joint = sim.data.joint(sim.model.body(name).jntadr[0])
    joint.qpos[:3] = BIN[0], BIN[1], BIN_FLOOR+CAN_HALF
    sim.step(None, .1)      # only the real position counts, not the learned path


def session(code, path, fail=()):
    sim, arbiter, study, now, seen = RobotSim(), Arbiter(), Study(code, path), 0., []
    while not study.done:
        text = study.tick(now, sim, arbiter)
        now += .5
        if study.phase == "rating":
            arbiter.stopped = False
            study.tick(now, sim, arbiter)
            assert arbiter.stopped
            assert not study.key(ord("8")) and study.key(ord("6"))
        elif study.phase == "ready":
            assert arbiter.stopped and sim.target in text.lower().replace("red", "coral")
            seen.append(arbiter.active)
            arbiter.stopped = False
            study.tick(now, sim, arbiter)
            if len(seen) in fail:
                deliver(sim, next(n for n in ("coral", "blue") if n != sim.target))    # the wrong one
                study.tick(now+1, sim, arbiter)
                assert study.phase == "run"
                now += LIMIT
            else:
                now += 10
                deliver(sim, sim.target)
    sim.close()
    return seen


def test_session_order_results_and_failure(tmp_path):
    path = tmp_path/"r.csv"
    assert session("P01", path, fail=(2,)) == [Source.HAND]*4 + [Source.PHONE]*4
    assert session("P02", path) == [Source.PHONE]*4 + [Source.HAND]*4
    rows = read(path)
    assert len(rows) == 20
    timed = [r for r in rows if r["participant"] == "P01" and r["kind"] == "timed"]
    assert [r["success"] for r in timed] == ["0", "1", "1", "1", "1", "1"]
    assert float(timed[0]["seconds"]) == LIMIT and float(timed[1]["seconds"]) == pytest.approx(10, abs=.6)
    with pytest.raises(ValueError):
        Study("P01", path)
    with pytest.raises(ValueError):
        Study("Anna", path)
    assert "Complete participants: 2" in analyse(rows) and "too few" in analyse(rows)


def rows(n, gap, order=None):
    for i in range(1, n+1):
        for control, trial in itertools.product(("hand", "joystick"), (1, 2, 3, 0)):
            yield {"participant": f"P{i:02}", "order": order or ("hand-joystick" if i % 2 else "joystick-hand"),
                   "control": control, "kind": "timed" if trial else "rating", "trial": str(trial),
                   "target": TARGETS[trial-1] if trial else "", "success": "1", "pickups": "1", "stops": "0",
                   "path_m": "2", "ease_1_to_7": "5", "seconds": str(30 + i + (gap if control == "hand" else 0))}


def test_analysis_finds_a_difference_and_skips_pilot_and_unfinished():
    data = list(rows(10, -8)) + [{**r, "participant": "P00"} for r in rows(1, 90)] + list(rows(11, 0))[-2:]
    text = analyse(data)
    line = next(x for x in text.splitlines() if x.startswith("Time ("))
    assert "Complete participants: 10" in text and "P11 (hand first 1" in text and "-8.00" in line and "0.002" in line


def test_unbalanced_order_gives_a_warning_and_no_test():
    text = analyse(list(rows(8, 20, "hand-joystick")))
    assert "WARNING" in text and "95%" not in text


@pytest.mark.parametrize("change", [{"trial": "2", "target": "blue"}, {"success": "0", "seconds": "0"},
                                    {"success": "0", "seconds": "50"}, {"seconds": "nan"}, {"seconds": "121"}])
def test_damaged_rows_leave_the_person_out(change):
    data = list(rows(2, 0))
    data[0].update(change)
    complete, left_out = people(data)
    assert list(complete) == ["P02"] and list(left_out) == ["P01"]


def start(path, code="P01"):
    sim, arbiter, study = RobotSim(), Arbiter(), Study(code, path)
    study.tick(0., sim, arbiter)
    arbiter.stopped = False
    study.tick(1., sim, arbiter)
    assert study.phase == "run"
    return sim, arbiter, study


def test_late_delivery_is_a_failure_and_quick_stops_count(tmp_path):
    sim, arbiter, study = start(tmp_path/"r.csv")
    for _ in range(2):
        arbiter.stop("keyboard stop")
        arbiter.stopped = False         # started again before the next tick
    deliver(sim, "coral")
    assert "Time is up" in study.tick(1.+LIMIT+.1, sim, arbiter)
    row, = read(tmp_path/"r.csv")
    assert row["success"] == "0" and float(row["seconds"]) == LIMIT and row["stops"] == "2"


def test_keys_are_locked_during_an_attempt_and_interruption_is_saved(tmp_path):
    _, _, study = start(tmp_path/"r.csv")
    assert study.allows(ord(" ")) and not any(study.allows(ord(k)) for k in "cs+-123an")
    study.close()
    study.close()
    row, = read(tmp_path/"r.csv")
    assert row["kind"] == "interrupted" and "date" not in row
    assert "not finished or not valid: P01" in analyse([row])


def test_held_open_hand_can_start_again():
    from test_vision_controls import hand, play
    from tricontrol.vision.hand import HandController
    controller = HandController()
    assert sum(i.resume for i in play(controller, [hand()]*40)) == 1
    controller.rearm()
    assert sum(controller.update(hand(), None, 10+i/30).resume for i in range(40)) == 1


@pytest.mark.parametrize("extra", ["--record", "--show-camera", "--no-camera"])
def test_study_refuses_recording(extra):
    with pytest.raises(SystemExit):
        main(["--study", "P01", extra])


def test_compare_is_calibrated():
    rng = np.random.default_rng(1)
    p = [compare(rng.normal(size=8), rng.normal(size=8), rng)[3] for _ in range(300)]
    assert .02 < np.mean(np.array(p) < .05) < .09
    assert compare([1]*20, [0]*20, rng)[3] > 0
    assert analyse([]).endswith("No results to compare yet.")
