"""Integration tests with real MuJoCo dynamics and offscreen rendering."""
import itertools
from time import perf_counter

import mujoco as mj
import numpy as np
import pytest

from tricontrol.contracts import ControlIntent, RobotState, Source
from tricontrol.sim.robot import (ARM, BRAKE, MAX_ACCEL, MAX_SPEED, REACH_HIGH, REACH_LOW, RobotSim, _joints,
                                  _reach)
from tricontrol.sim.teach import _metres as _xyz, fit
from tricontrol.sim.scene import BIN, BIN_FLOOR, CANS, CAN_HALF


@pytest.fixture
def sim():
    robot = RobotSim(seed=0)
    try:
        yield robot
    finally:
        robot.close()


def command(**kwargs):
    return ControlIntent(Source.EYES, 0., **kwargs)


def test_room_and_arm(sim):
    m = sim.model
    assert m.nlight >= 2 and m.light_castshadow.any()
    for name in ("bench0", "bench1", "bin_floor", "crate0", "crate1", "crate2"):
        assert m.geom(name).contype[0] != 0
    assert len({m.geom(name).matid[0] for name in CANS}) == 3
    for name in CANS:
        assert m.jnt_type[m.body(name).jntadr[0]] == mj.mjtJoint.mjJNT_FREE
    for name in ("turn", "shoulder", "elbow", "wrist"):
        assert m.joint(name).limited[0]
    assert m.nq == 4 + 7*len(CANS)      # no wheels: just the arm and the canisters


def test_cameras(sim):
    images = [sim.render(name, 360, 240) for name in ("follow", "gripper", "overview")]
    for image in images:
        assert image.shape == (240, 360, 3) and image.dtype == np.uint8
        assert image.std() > 25
        assert np.mean(np.all(image == 0, axis=-1)) < .001
    assert not np.array_equal(images[0], images[1])
    assert not np.array_equal(images[0], images[2])
    # Red canister near the middle of the gripper view, in RGB channel order.
    red, green, blue = np.moveaxis(images[1][100:160, 120:180].astype(int), -1, 0)
    assert np.mean((red > 2*green) & (red > 2*blue)) > .05
    assert sim.render("overview", 1000, 750).shape == (750, 1000, 3)
    with pytest.raises(ValueError):
        sim.render("bad", 10, 10)
    sim.close()
    sim.close()


def test_time_none_reset_and_clamps(sim):
    initial = sim.reset()
    assert isinstance(initial, RobotState)
    state = sim.step(command(drive=5, turn=-8, arm_z=2, grip=5), .1876)
    assert state.time == pytest.approx(.1876)
    sim.reset()
    assert sim.step(command(drive=1, turn=-1, arm_z=1, grip=1), .1876) == state
    settled = sim.step(None, 1.)
    assert settled.grip == pytest.approx(1)
    assert sim.step(None, .1).gripper_pos == settled.gripper_pos
    assert sim.step(command(grip=-4), 1.).grip == 0
    assert sim.reset() == initial


@pytest.mark.parametrize("bad", [dict(arm_y=np.nan), dict(drive=np.inf), dict(grip=np.nan),
                                 dict(valid=False), dict(turn=-np.inf)])
def test_invalid_intent_latches_stop(sim, bad):
    state = sim.step(command(**bad), .1)
    assert state.stopped and state.stop_reason
    assert sim.step(command(drive=1), .1).gripper_pos == state.gripper_pos
    assert np.isfinite(sim.data.qpos).all()
    with pytest.raises(ValueError):
        sim.step(None, np.nan)


def velocities(sim):
    return sim.data.qvel[ARM].copy()


@pytest.mark.parametrize("pick", [False, True], ids=["moving", "picking"])
def test_stop_latency_and_latch(sim, pick):
    if pick:
        before = sim.step(command(confirm=True), 1.65)
        assert sim.busy and not before.holding
    else:
        before = sim.step(command(drive=-1, turn=.8), .5)
    assert np.linalg.norm(velocities(sim)) > .2
    for i in range(25):
        v = velocities(sim)
        state = sim.step(command(stop=True, resume=True) if i == 0 else None, .005)
        assert state.stopped and state.stop_reason and not sim.busy
        assert np.all(abs(velocities(sim) - v) <= BRAKE*.005 + 1e-10)
        if np.max(abs(velocities(sim))) < 1e-9:
            break
    latency = state.time-before.time
    print(f"{'pick' if pick else 'drive'} braking {latency*1000:.1f} ms")
    assert latency <= .080001
    result = sim.step(command(drive=1, arm_x=1, confirm=True), .6)
    assert result.gripper_pos == state.gripper_pos
    assert result.stopped and not result.holding and not sim.busy
    assert not sim.step(command(resume=True), .1).stopped
    assert sim.step(command(drive=-1), .2).gripper_pos != state.gripper_pos


def test_500_random_commands(sim):
    rng = np.random.default_rng(42)
    limited = sim.model.jnt_limited.astype(bool)
    addresses = sim.model.jnt_qposadr[limited]
    low, high = sim.model.jnt_range[limited].T
    v = velocities(sim)
    for _ in range(500):
        axes = rng.uniform(-2, 2, 5)
        cmd = command(**dict(zip(("drive", "turn", "arm_x", "arm_y", "arm_z"), axes)),
                      grip=rng.uniform(-.5, 1.5))
        sim.step(cmd, .037)
        qpos = sim.data.qpos
        assert np.isfinite(qpos).all() and np.isfinite(sim.data.qvel).all()
        assert np.all(low <= qpos[addresses]) and np.all(qpos[addresses] <= high)
        current = velocities(sim)
        assert np.all(abs(current) <= MAX_SPEED + 1e-9)
        assert np.all(abs(current-v) <= .037*MAX_ACCEL + 1e-9)
        v = current
    assert not sim.data.warning.number.any()


@pytest.mark.parametrize("axis", range(3))
def test_cartesian_manual_ik(sim, axis):
    start = sim.reset().gripper_pos
    state = sim.step(command(**{("arm_x", "arm_y", "arm_z")[axis]: 1}), .3)
    movement = np.array(state.gripper_pos)-start
    assert movement[axis] > .04
    assert max(abs(np.delete(movement, axis))) < .02


def test_manual_magnet(sim):
    assert sim.step(command(grip=.5), .6).grip == pytest.approx(.5)
    assert not sim.step(command(grip=1), .6).holding
    sim.step(command(grip=0), 1.)
    sim.step(command(arm_x=1), .7)
    sim.step(None, .25)
    sim.step(command(arm_z=-1), 1.)
    sim.step(None, .25)
    assert sim.step(command(grip=1), .75).holding == "coral"
    sim.step(command(arm_z=1), .65)
    assert sim.data.body("coral").xpos[2] > .7
    assert sim.step(command(grip=0), .8).holding is None
    assert not sim.data.eq_active.any()
    assert sim.data.body("coral").xpos[2] < .6


def test_no_target(sim):
    for name in CANS:
        sim.data.joint(sim.model.body(name).jntadr[0]).qpos[0] = 2.
    before = sim.step(None, .5)
    after = sim.step(command(confirm=True), .5)
    assert not sim.busy and "reach" in sim.status
    assert after.gripper_pos == before.gripper_pos and after.holding is None


def assist(sim):
    start = sim.data.time
    state = sim.step(command(confirm=True), 1/30)
    assert sim.busy
    for _ in range(300):
        old = state
        state = sim.step(None, 1/30)
        if not old.holding and state.holding:
            assert np.linalg.norm(sim.data.body(state.holding).xpos-state.gripper_pos) < .018
            assert sim.data.eq_active.sum() == 1
        if not sim.busy:
            break
    assert not sim.busy and 2. < state.time-start < 10., sim.status
    return state


def test_pick_deliver(sim):
    start = perf_counter()
    picked = assist(sim)
    assert picked.holding == "coral" and picked.delivered == 0
    assert sim.data.body("coral").xpos[2] > .8
    placed = assist(sim)
    elapsed = perf_counter()-start
    print(f"Pick, place: {placed.time:.3f} simulated s / {elapsed:.3f} real s"
          f" = {placed.time/elapsed:.1f}x without rendering")
    assert placed.delivered == 1 and placed.holding is None
    assert np.allclose(sim.data.body("coral").xpos, (*BIN, BIN_FLOOR+CAN_HALF), atol=.005)
    assert sim.step(None, .5).delivered == 1


def test_all_objects_reachable_and_stop_preserves_grasp(sim):
    for i in range(3):
        picked = assist(sim)
        assert picked.holding and picked.delivered == i
        if i == 0:
            sim.step(command(confirm=True), .9)
            stopped = sim.step(command(stop=True), .2)
            assert stopped.holding == picked.holding and stopped.stopped and not sim.busy
            sim.step(command(resume=True), .1)
        assert assist(sim).delivered == i+1
    assert sim.reset().delivered == 0 and not sim.data.eq_active.any()


def test_bin_counts_resting_objects_only(sim):
    joint = sim.model.body("coral").jntadr[0]
    can = sim.data.joint(joint)
    can.qpos[:3] = (*BIN, BIN_FLOOR+CAN_HALF+.004)
    can.qvel[2] = -.12
    assert sim.step(None, .005).delivered == 0
    assert sim.step(None, .5).delivered == 1
    can.qpos[1] += .4
    assert sim.step(None, .005).delivered == 0


def test_picks_the_nearest(sim):
    sim.step(command(arm_y=1), .7)
    sim.step(None, .25)
    sim.step(command(confirm=True), .005)
    for _ in range(1000):
        state = sim.step(None, .005)
        if state.holding:
            break
    assert state.holding == "blue"


def test_left_is_left_on_the_main_view(sim):
    right, up = sim.data.cam_xmat[sim.model.camera("follow").id].reshape(3, 3).T[:2]
    assert right[1] < -.99      # +y, the robot's left, points to screen left
    assert abs(right[0]) < .05 and up[0] > .5   # forward is straight up the screen


@pytest.mark.parametrize("push", [v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)])
def test_arm_stays_in_reach_and_never_jams(sim, push):
    """Push the hand to every edge of its reach, then bring it back."""
    move = lambda sign: command(**{k: sign*v for k, v in zip(("arm_x", "arm_y", "arm_z"), push)})
    for sign, steps in ((1, 50), (-1, 20)):
        start = np.array(sim.step(None, .01).gripper_pos)
        for _ in range(steps):
            end = np.array(sim.step(move(sign), .06).gripper_pos)
            reach = sim._hand_reach()
            assert np.all(reach >= REACH_LOW-.006) and np.all(reach <= REACH_HIGH+.006)
            shoulder, elbow = sim.data.body("turret").xpos, sim.data.body("forearm").xpos
            wrist = sim.data.body("wrist")
            # The elbow stays above the line from shoulder to wrist, and the magnet points down.
            along = np.linalg.norm(elbow[:2]-shoulder[:2])/np.linalg.norm(wrist.xpos[:2]-shoulder[:2])
            assert elbow[2] > shoulder[2] + min(along, 1)*(wrist.xpos[2]-shoulder[2])
            assert wrist.xmat[8] > .98
    assert np.linalg.norm(end-start) > .15


def test_held_object_stays_upright_while_swinging(sim):
    name = assist(sim).holding
    sim.step(command(confirm=True), 1/30)
    while sim.busy and sim.step(None, .02).holding:
        assert sim.data.body(name).xmat[8] > .995


def test_small_commands_move_by_millimetres(sim):
    start = np.array(sim.step(None, .1).gripper_pos)
    sim.step(command(arm_y=.1), .25)
    nudge = np.array(sim.step(None, .5).gripper_pos) - start
    assert .001 < nudge[1] < .003 and np.all(abs(nudge[[0, 2]]) < .0002)
    fast = sim.step(command(arm_y=1), .5).gripper_pos[1] - start[1]
    assert fast > .1


def test_measurements_in_millimetres(sim):
    where, target = sim.measure()
    assert where == "X 465  Y 0  Z 874 mm   Magnet OFF"
    assert target.startswith("Red: 0 ") and "225 out" in target and "243 down" in target
    sim.step(command(arm_x=1), .705)
    sim.step(None, .25)
    sim.step(command(arm_z=-1), 1.2)
    sim.step(None, .25)
    assert sim.measure()[1] == "Red: PINCH NOW"
    assert sim.step(command(grip=1), .8).holding == "coral"
    assert sim.measure()[1].startswith("Bin: ") and "left" in sim.measure()[1]


def hover(sim, dx, dy, dz):
    sim.data.qpos[ARM] = _joints(_reach(.69+dx, dy, .575+dz))
    mj.mj_forward(sim.model, sim.data)


@pytest.mark.parametrize("dx,dy,dz", [(.03, 0, .01), (-.03, 0, .01), (0, .03, .01), (0, -.03, .01), (0, 0, .04), (.02, .02, .03)])
def test_magnet_pulls_in_holds_and_releases(sim, dx, dy, dz):
    hover(sim, dx, dy, dz)
    assert sim.step(command(grip=1), .8).holding == "coral"
    assert "Magnet ON" in sim.measure()[0]
    can = sim.data.body("coral")
    for _ in range(10):         # shake it about
        sim.step(command(arm_z=1, arm_y=1), .15)
        sim.step(command(arm_y=-1), .15)
        assert np.linalg.norm(can.xpos-sim._tip.xpos) < .006 and can.xmat[8] > .97
    assert can.xpos[2] > .7
    assert sim.step(command(grip=0), .1).holding == "coral"    # the coil needs a moment
    assert sim.step(command(grip=0), .2).holding is None
    assert not sim.data.xfrc_applied.any()


@pytest.mark.parametrize("dx,dz", [(.06, .01), (0, .08)])
def test_magnet_ignores_far_objects(sim, dx, dz):
    hover(sim, dx, 0, dz)
    before = sim.data.body("coral").xpos.copy()
    assert sim.step(command(grip=1), .8).holding is None
    assert np.allclose(sim.data.body("coral").xpos, before, atol=.001)


def test_low_sweep_does_not_knock_canisters_over(sim):
    hover(sim, 0, .25, 0)
    sim.step(command(arm_y=-1), 1.6)
    for name in CANS:
        assert sim.data.body(name).xmat[8] > .999 and sim.data.body(name).xpos[2] > .57


@pytest.mark.parametrize("axis", ["arm_y", "turn"])
def test_right_always_turns_right_and_mirrors_left(sim, axis):
    """Sweep from far left to far right at several distances without getting stuck."""
    for distance in (REACH_LOW[1], .6, REACH_HIGH[1]):
        for side in (-1, 1):
            sim.reset()
            sim.data.qpos[ARM] = _joints((-side*1.9, distance, .7))
            mj.mj_forward(sim.model, sim.data)
            last = -side*1.9
            for _ in range(38):
                sim.step(command(**{axis: side}), .25)
                turn, now, _ = sim._hand_reach()
                assert side*(turn-last) > .03 or side*turn > 1.7
                assert now == pytest.approx(distance, abs=.01)
                last = turn
            assert side*last > 1.89


def hand_demo(sim, wander=True):
    """Carry the blue canister to the box by hand, with pauses and a detour."""
    def go(goal, grip, tol=.02):
        for _ in range(900):
            now = sim._hand_reach()
            error = (np.array(goal)-now)*(now[1], 1, 1)
            if abs(error).max() < tol or sim.learned:
                return
            v = np.clip(error*6, -1, 1)
            sim.step(command(turn=v[0], arm_x=v[1], arm_z=v[2], grip=grip), 1/30)
        raise AssertionError("did not arrive")
    turn, distance, _ = _reach(*sim.data.body("blue").xpos)
    go((turn, distance, .8), 0)
    go((turn, distance, .595), 1, .008)
    sim.step(command(grip=1), .5)
    assert sim.status == "Holding blue"
    for goal in ([(.6, .6, .8), (.9, .8, .9), (.6, .75, .85), (1.1, .7, .8)] if wander else [(.6, .7, .8)]):
        go(goal, 1, .03)
        sim.step(command(grip=1), .5)
    go((*_reach(BIN[0]+.07, BIN[1], 0)[:2], .68), 1)
    for _ in range(90):
        sim.step(command(grip=0), 1/30)
        if sim.learned:
            return
    raise AssertionError("not learned")


def true_counts(sim):
    """(table, box) from the simulator's own positions."""
    p = [sim.data.body(n).xpos for n in CANS if n != sim._holding]
    return (sum(abs(x[0]-.772) < .24 and abs(x[1]) < .405 and .55 < x[2] < .6 for x in p),
            sum(abs(x[0]-BIN[0]) < .247 and abs(x[1]-BIN[1]) < .152 and x[2] < .62 for x in p))


def test_learns_once_then_repeats_and_sensor_counts(sim):
    assert not sim.start_repeat()
    hand_demo(sim)
    sim.learned = False
    assert sim.start_repeat()
    sim.sensor.events.clear()
    seen = []
    while sim.sensor.counts.boxes < 2:
        sim.step(None, 1/30)
        assert sim.repeating and sim.data.time < 150, sim.status
        for _, counts in sim.sensor.events:
            assert (counts.table, counts.box) == true_counts(sim)
            seen.append((counts.table, counts.box))
        sim.sensor.events.clear()
    one_box = [(2, 0), (2, 1), (1, 1), (1, 2), (0, 2), (0, 3), (3, 0)]
    assert seen == one_box[1:] + one_box     # the first was taken during the demonstration
    assert sim.sensor.counts.total == 6 and sim.repeats == 5     # the first was carried by hand


def test_repeat_follows_the_learned_route_without_pauses_or_loops(sim):
    hand_demo(sim)
    path = sim.teacher.path
    length = np.linalg.norm(np.diff(_xyz(path), axis=0), axis=1)
    assert length.max() < 2*length.mean() and length.min() > .4*length.mean()
    start, goal = np.array([-.3, .7, .575]), np.array([1.5, .7, .6])
    route = fit(path, start, goal, .818, REACH_LOW, REACH_HIGH)
    assert np.allclose(route[0, :2], start[:2]) and np.allclose(route[-1, :2], goal[:2])
    assert route[:, 2].min() >= .818-1e-9 and np.allclose(route[[0, -1], 2], .818)
    assert route[:, 2].max() > .83      # the person lifted it higher in the middle


@pytest.mark.parametrize("when", ["moving", "carrying"])
def test_stop_ends_repeat_and_keeps_the_canister(sim, when):
    hand_demo(sim, False)
    sim.start_repeat()
    while when == "carrying" and not (sim._holding and sim._action and sim._action.stage == "swing"):
        sim.step(None, 1/30)
    sim.step(None, .3)
    held = sim._holding
    sim.step(command(stop=True), .2)
    assert not sim.repeating and sim._holding == held and not velocities(sim).any()
    sim.step(command(resume=True), 1.)
    assert not sim.repeating and not sim.busy       # only an explicit start repeats again


def test_missing_the_box_is_not_learned(sim):
    sim.data.qpos[ARM] = _joints(_reach(.69, 0, .58))
    mj.mj_forward(sim.model, sim.data)
    sim.step(command(grip=1), .8)
    for _ in range(40):
        sim.step(command(grip=1, turn=.5, arm_z=.6), 1/30)
    sim.step(command(grip=0), 4.)
    assert not sim.learned and sim.teacher.path is None and not sim.start_repeat()


def put(sim, name, pos, quat=(1, 0, 0, 0)):
    joint = sim.data.joint(sim.model.body(name).jntadr[0])
    joint.qpos[:] = [*pos, *quat]
    mj.mj_forward(sim.model, sim.data)


@pytest.mark.parametrize("where,expected", [
    ([(0, 0), (-.145, 0), (.145, 0)], 3),
    ([(0, 0), (-.094, 0), (.094, 0)], 3),                 # touching
    ([(.19, .1), (-.19, -.1)], 2),                        # in the corners
    ([], 0)])
def test_sensor_counts_any_layout(sim, where, expected):
    for name, (dx, dy) in zip(CANS, where):
        put(sim, name, (BIN[0]+dx, BIN[1]+dy, BIN_FLOOR+CAN_HALF))
    assert sim.sensor._box.measure(sim.model, sim.data) == expected
    assert sim.sensor._table.measure(sim.model, sim.data) == 3-expected


def test_sensor_counts_a_fallen_canister_and_ignores_the_floor(sim):
    put(sim, "coral", (BIN[0], BIN[1], BIN_FLOOR+.046), (.7071, .7071, 0, 0))
    put(sim, "blue", (-1, 0, .055))
    assert sim.sensor._box.measure(sim.model, sim.data) == 1
    assert sim.sensor._table.measure(sim.model, sim.data) == 1


def test_sensor_keeps_its_count_while_the_arm_hides_the_table(sim):
    sim.data.qpos[ARM] = _joints(_reach(.69, 0, .6))
    mj.mj_forward(sim.model, sim.data)
    assert sim.sensor._table.measure(sim.model, sim.data) is None
    sim.step(None, 1.)
    assert sim.sensor.counts.table == 3


def test_movement_file(sim, tmp_path):
    hand_demo(sim, False)
    file = tmp_path/"movement.json"
    sim.teacher.save(file)
    path, sim.teacher.path = sim.teacher.path, None
    assert sim.teacher.load(file, REACH_LOW, REACH_HIGH) and np.allclose(sim.teacher.path, path, atol=1e-4)
    for bad in ("", "{}", '{"turn_distance_height": [[1, 2, 3]]}', '{"turn_distance_height": "x"}'):
        file.write_text(bad)
        assert not sim.teacher.load(file, REACH_LOW, REACH_HIGH)
    assert not sim.teacher.load(tmp_path/"none.json", REACH_LOW, REACH_HIGH)


def test_sensor_never_counts_the_arm(sim):
    for turn, distance, z in itertools.product(np.arange(-1.9, 1.91, .1), (.34, .46, .6, .74, .88), (.574, .6, .64, .7, .818, 1.)):
        sim.data.qpos[ARM] = _joints((turn, distance, z))
        mj.mj_forward(sim.model, sim.data)
        assert sim.sensor._table.measure(sim.model, sim.data) in (None, 3)
        assert sim.sensor._box.measure(sim.model, sim.data) in (None, 0)
