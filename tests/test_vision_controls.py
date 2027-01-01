import numpy as np
import pytest
from tricontrol.vision.eyes import EyeController, EyeFeatures as F, MediaPipeFaceTracker, features_from_blendshapes
from tricontrol.vision.filters import OneEuroFilter
from tricontrol.vision.hand import HandController
from tricontrol.vision.camera import CameraCapture
from tricontrol.vision.overlay import canvas, draw


def hand(kind="open", x=.5, y=.5, size=.16):
    """Upright hand whose palm centre is (x, y); drawn in height units, then normalised to 4:3."""
    p = np.zeros((21, 2))
    for f, fx in enumerate((-.3, -.1, .1, .3)):
        base = 5 + 4 * f
        reach = (1, 1.45, 1.15, .8) if kind == "fist" else (1, 1.45, 1.75, 2.0)
        for j, r in enumerate(reach):
            p[base + j] = fx, -r
    p[1:5] = [(-.3, -.2), (-.6, -.5), (-.8, -.8), (-1.0, -1.0)]
    if kind == "pinch":
        p[4] = p[8] + (.1, .1)
    p *= size / np.linalg.norm(p[9])
    p -= p[[0, 5, 9, 13, 17]].mean(axis=0)
    return p / (4 / 3, 1) + (x, y)


def play(c, frames, start=0.0, dt=1 / 30):
    return [c.update(f, None, start + i * dt) if isinstance(c, HandController)
            else c.update(f, start + i * dt) for i, f in enumerate(frames)]


@pytest.mark.parametrize("kw,axis,sign", [({"x": .8}, "arm_y", 1), ({"x": .2}, "arm_y", -1),
    ({"y": .2}, "arm_z", 1), ({"y": .8}, "arm_z", -1), ({"size": .26}, "arm_x", 1), ({"size": .08}, "arm_x", -1)])
def test_hand_directions(kw, axis, sign):
    out = play(HandController(), [hand(**kw)] * 10)[-1]
    assert getattr(out, axis) * sign > .5 and out.drive == out.turn == 0
    assert all(abs(getattr(out, a)) < .05 for a in {"arm_x", "arm_y", "arm_z"} - {axis})


def test_hand_centre_is_still_and_fist_halts_at_once_then_stops():
    c = HandController()
    o = c.update(hand(), None, 0)
    assert o.valid and not o.stop and o.arm_x == o.arm_y == o.arm_z == 0
    c.update(hand(x=.7), None, .03)
    first = c.update(hand("fist", x=.7), None, .06)
    assert not first.stop and first.arm_x == first.arm_y == first.arm_z == 0
    assert c.update(hand("fist", x=.7), None, .19).stop


def test_open_palm_resumes_once_at_half_a_second():
    c = HandController()
    assert not c.update(hand(), None, 0).resume and not c.update(hand(), None, .49).resume
    assert c.update(hand(), None, .5).resume and not c.update(hand(), None, 1.2).resume


def test_interrupted_or_moving_palm_does_not_resume():
    c = HandController()
    c.update(hand(), None, 0), c.update(hand("fist"), None, .3)
    assert not c.update(hand(), None, .6).resume
    c = HandController()
    assert not any(o.resume for o in play(c, [hand(x=.2 + .02 * i) for i in range(30)]))


def test_pinch_grips_and_reopening_after_fist_keeps_object():
    c = HandController()
    assert c.update(hand(), None, 0).grip is None
    assert c.update(hand("pinch"), None, .1).grip == 1
    assert c.update(hand(), None, .2).grip == 1     # a brief opening does not release
    c.update(hand("pinch"), None, .22)
    c.update(hand(), None, .24)
    assert c.update(hand(), None, .55).grip == 0
    c.update(hand("pinch"), None, .6)
    c.update(hand("fist"), None, .65)
    assert c.update(hand("fist"), None, .78).grip is None
    assert c.update(hand(), None, .8).grip is None


def test_lost_hand_limit_and_bad_input():
    c = HandController()
    c.update(hand(x=.8), None, 1)
    lost = c.update(None, None, 1.19)
    assert lost.valid and lost.arm_y == 0
    assert not c.update(None, None, 1.501).valid
    assert not c.update(np.full((21, 2), np.nan), None, 1.6).valid
    assert c.update(hand(), None, 1.1).stamp == 1.6    # out of order ignored


OPEN = dict(left_blink=.1, right_blink=.1)
SHUT = F(0, 0, .9, .9)


@pytest.mark.parametrize("x,y,axis,sign", [(1, 0, "turn", 1), (-1, 0, "turn", -1), (0, 1, "drive", 1), (0, -1, "drive", -1)])
def test_gaze_directions(x, y, axis, sign):
    out = play(EyeController(), [F(x, y, **OPEN)] * 20)[-1]
    assert getattr(out, axis) * sign > .5
    assert out.arm_x == out.arm_y == out.arm_z == 0 and out.grip is None


def test_gaze_centre_neutral_and_blendshape_sign():
    assert play(EyeController(), [F(.25, -.25, **OPEN)] * 20)[-1].turn == 0
    assert features_from_blendshapes({"eyeLookOutLeft": 1, "eyeLookInRight": 1}).gaze_x == 1


@pytest.mark.parametrize("closed,confirm,stop", [(.1, 0, 0), (.39, 0, 0), (.79, 0, 0), (.81, 1, 0), (1.49, 1, 0), (1.6, 0, 1)])
def test_blink_lengths(closed, confirm, stop):
    c = EyeController()
    gaze = F(1, 1, **OPEN)
    c.update(gaze, 1)
    during = [c.update(SHUT, 2), c.update(SHUT, 2 + closed - .001)]
    after = [c.update(gaze, 2 + closed), c.update(gaze, 2.1 + closed)]
    assert all(o.drive == o.turn == 0 for o in during)
    assert sum(o.confirm for o in after) == confirm and any(o.stop for o in during) == stop


def test_one_eye_or_flicker_is_not_a_long_blink():
    c = EyeController()
    wink = play(c, [F(0, 0, .9, .1)] * 60)
    flicker = play(c, [SHUT, F(0, 0, **OPEN)] * 30, start=5)
    assert not any(o.stop or o.confirm for o in wink + flicker)


def test_lost_face():
    c = EyeController()
    c.update(F(1, 1, **OPEN), 1)
    assert c.update(None, 1.19).valid and not c.update(None, 1.21).valid


GOOD = {"centre": [(.1, 0)] * 5, "left": [(.5, 0)] * 5, "right": [(-.3, 0)] * 5, "up": [(.1, .3)] * 5, "down": [(.1, -.4)] * 5}


def test_calibration():
    c = EyeController()
    c.calibrate(GOOD)
    assert play(c, [F(.1, 0, **OPEN)] * 5)[-1].turn == 0
    before = c.calibration
    for bad in ({**GOOD, "left": GOOD["right"], "right": GOOD["left"]}, {**GOOD, "up": [(.1, 0)] * 5},
                {**GOOD, "down": [(.1, -.4)]}, {**GOOD, "left": [(1, 0), (0, 0)] * 4},
                {k: v for k, v in GOOD.items() if k != "up"}):
        with pytest.raises(ValueError):
            c.calibrate(bad)
    assert c.calibration == before


def test_missing_face_model_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="face_landmarker.task"):
        MediaPipeFaceTracker(tmp_path / "none.task")


def test_filter_ignores_old_stamps():
    f = OneEuroFilter()
    assert f.update(0, 1) == 0 and f.update(9, 1) == 0 and 0 < f.update(1, 1.1) < 1


def test_camera_keeps_newest_and_releases():
    class Reader:
        n, released = 0, False
        def read(self):
            self.n += 1
            return self.n <= 50, np.full((2, 2, 3), self.n, np.uint8)
        def release(self):
            self.released = True
    r = Reader()
    c = CameraCapture(reader=r).start()
    c._thread.join(2)
    assert c.latest(0).image[0, 0, 0] == 50 and c.latest(0) is None
    c.stop()
    assert r.released


def test_overlay_leaves_input_alone():
    base = canvas()
    out = draw(base, landmarks=hand(), eyes=F(0, 0, 0, 0, (.55, .4), (.45, .4)), gaze=(1, 0), blink=.5)
    assert out.shape == base.shape and (out != base).any() and (base == canvas()).all()


class _FlakyReader:
    """Empty reads first, like a webcam that is still starting."""

    def __init__(self, empty):
        self.empty = empty

    def read(self):
        import numpy as np
        if self.empty:
            self.empty -= 1
            return False, None
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        pass


def test_camera_survives_empty_reads_while_starting():
    from tricontrol.vision.camera import CameraCapture
    with CameraCapture(reader=_FlakyReader(3), read_grace=2.0) as cam:
        assert cam.latest(1.5) is not None


def test_camera_ends_when_reads_stay_empty():
    import time
    from tricontrol.vision.camera import CameraCapture
    with CameraCapture(reader=_FlakyReader(10**6), read_grace=0.1) as cam:
        assert cam.latest(0.5) is None
        time.sleep(0.1)
        assert cam.ended


def test_small_hand_movement_is_enough_and_sensitivity_scales_it():
    def reach(sensitivity):
        c = HandController()
        c.sensitivity = sensitivity
        return play(c, [hand(x=.58)] * 30)[-1].arm_y
    assert reach(1.0) > .4
    assert reach(.5) < reach(1.0) < reach(2.0)


def test_one_misread_fist_does_not_lock_the_robot():
    out = play(HandController(), [hand()] * 5 + [hand("fist")] * 2 + [hand()] * 5)
    assert not any(o.stop for o in out)


def test_fingers_tilted_to_the_camera_are_not_a_fist():
    flat = hand("open") * (4 / 3, 1)
    world = np.c_[(flat - flat.mean(axis=0)) * .09 / .16, np.zeros(21)]
    picture = hand("fist")          # foreshortened fingers look like a fist in 2D
    c = HandController()
    assert not any(c.update(picture, None, i / 30, world).stop for i in range(20))


def train(frames):
    from tricontrol.vision.training import HandTrainer
    t, now = HandTrainer(), 0.0
    for frame in frames:
        step = t.index
        while t.index == step and now < 200:
            t.update(frame, None, now)
            now += 1 / 30
    return t


def test_training_learns_the_person():
    small = dict(size=.12)
    t = train([hand(y=.6, **small), hand(x=.6, y=.6, **small), hand(x=.38, y=.6, **small), hand(y=.5, **small),
               hand(y=.72, **small), hand(y=.6, size=.16), hand(y=.6, size=.09),
               hand("pinch", y=.6, **small), hand("fist", y=.6, **small)])
    assert t.done and not t.missed
    c = HandController()
    c.apply(t.profile())
    still = play(c, [hand(y=.6, **small)] * 10)[-1]
    assert still.arm_x == still.arm_y == still.arm_z == 0
    assert play(c, [hand(x=.58, y=.6, **small)] * 20, start=1)[-1].arm_y > .8
    assert play(c, [hand("pinch", y=.6, **small)] * 5, start=2)[-1].grip == 1
    assert play(c, [hand("fist", y=.6, **small)] * 10, start=3)[-1].stop
    assert any(o.resume for o in play(c, [hand(y=.6, **small)] * 20, start=4))


def test_training_never_gets_stuck():
    from tricontrol.vision.hand import HandConfig
    t = train([hand("fist", x=.9)] * 9)
    assert t.done and t.profile() == HandConfig()
    t = train([hand()] * 9)
    assert t.done and {"left", "near", "pinch", "fist"} <= set(t.missed)
    assert t.profile().center_x == pytest.approx(.5)


def test_sideways_movement_ignores_small_distance_changes():
    out = play(HandController(), [hand(x=.64, size=.19)] * 20)[-1]
    assert out.arm_y > .8 and out.arm_x == out.arm_z == 0


def test_recentre_makes_the_present_hand_neutral():
    c = HandController()
    frames = [hand(x=.4, y=.6, size=.1)] * 20
    assert play(c, frames)[-1].arm_y < -.5
    c.recentre()
    still = play(c, frames, start=1)[-1]
    assert still.arm_x == still.arm_y == still.arm_z == 0
    assert play(c, [hand(x=.54, y=.6, size=.1)] * 20, start=2)[-1].arm_y > .8


def test_training_asks_a_close_hand_to_move_back():
    from tricontrol.vision.training import HandTrainer
    t = HandTrainer()
    for i in range(60):
        message = t.update(hand(size=.48), None, i / 30)
    assert "BACK" in message and t.index == 0


@pytest.mark.parametrize("camera_x,side", [(.3, 1), (.7, -1)])
def test_hand_side_matches_screen_side(camera_x, side):
    """The camera sees your right hand on its left. Your right must be right on the screen."""
    from tricontrol.sim.robot import RobotSim
    landmarks = hand(x=camera_x)
    drawn = np.argwhere((draw(canvas(), landmarks=landmarks) != canvas()).any(axis=2))[:, 1].mean()
    assert side * (drawn - 320) > 50
    command = play(HandController(), [landmarks] * 15)[-1]
    sim = RobotSim()
    camera = sim.model.camera("follow").id
    def screen_x():
        return sim.data.cam_xmat[camera].reshape(3, 3)[:, 0] @ (sim._tip.xpos - sim.data.cam_xpos[camera])
    before = screen_x()
    sim.step(command, .6)
    assert side * (screen_x() - before) > .1
