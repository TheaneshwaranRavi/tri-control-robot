import pytest
from tricontrol.arbiter import Arbiter
from tricontrol.contracts import ControlIntent as I, Source as S


def running(source=S.HAND):
    a = Arbiter(source)
    assert a.update({source: I(source, 1.0, resume=source is not S.EYES, confirm=source is S.EYES)}, 1.0).resume
    return a


def test_starts_stopped_and_needs_resume():
    a = Arbiter()
    out = a.update({S.HAND: I(S.HAND, 1, arm_x=1)}, 1)
    assert out.stop and out.arm_x == 0


@pytest.mark.parametrize("source", list(S))
def test_each_source_can_resume_and_drive(source):
    a = running(source)
    assert a.update({source: I(source, 1.1, drive=.5)}, 1.1).drive == .5


@pytest.mark.parametrize("stopper", list(S))
def test_any_source_stops_and_latches(stopper):
    a = running()
    out = a.update({S.HAND: I(S.HAND, 1.1, arm_x=1, stop=stopper is S.HAND),
                    **({stopper: I(stopper, 1.1, stop=True)} if stopper is not S.HAND else {})}, 1.1)
    assert out.stop and out.arm_x == 0
    assert a.update({S.HAND: I(S.HAND, 1.2, arm_x=1)}, 1.2).stop


def test_stale_limit_then_explicit_resume():
    a = running()
    old = I(S.HAND, 1.1, arm_x=1)
    assert not a.update({S.HAND: old}, 1.39).stop
    assert a.update({S.HAND: old}, 1.41).stop
    assert a.update({S.HAND: I(S.HAND, 1.5, arm_x=1)}, 1.5).stop
    assert a.update({S.HAND: I(S.HAND, 1.6, resume=True)}, 1.6).resume


@pytest.mark.parametrize("intent", [None, I(S.HAND, 1.1, valid=False), I(S.HAND, 9.0)])
def test_missing_invalid_or_future_input_stops(intent):
    assert running().update({S.HAND: intent}, 1.1).stop


def test_inactive_source_cannot_drive_and_losing_it_is_harmless():
    a = running()
    out = a.update({S.HAND: I(S.HAND, 1.1), S.PHONE: I(S.PHONE, 1.1, drive=1),
                    S.EYES: I(S.EYES, 1.1, valid=False)}, 1.1)
    assert not out.stop and out.drive == 0


def test_switch_stops_first():
    a = running()
    a.set_active(S.PHONE)
    assert a.update({S.PHONE: I(S.PHONE, 1.1, drive=1)}, 1.1).stop


def test_confirm_fires_once_per_observation():
    a = running()
    i = I(S.HAND, 1.1, confirm=True)
    assert a.update({S.HAND: i}, 1.1).confirm
    assert not a.update({S.HAND: i}, 1.12).confirm


def test_stop_beats_resume_and_keyboard_resume_needs_health():
    a = Arbiter()
    a.request_resume()
    assert a.update({}, 1).stop
    assert a.update({S.HAND: I(S.HAND, 2)}, 2).stop   # earlier request was not kept
    assert a.update({S.HAND: I(S.HAND, 3, resume=True, stop=True)}, 3).stop
    a.request_resume()
    assert a.update({S.HAND: I(S.HAND, 4)}, 4).resume


def automatic():
    a = running()
    a.start_automatic()
    assert a.update({}, 1.1).resume and not a.update({}, 1.2).resume
    return a


def test_automatic_needs_no_hand_and_ignores_its_movement():
    a = automatic()
    out = a.update({S.HAND: I(S.HAND, 5, arm_x=1, grip=1)}, 5)
    assert not out.stop and out.arm_x == 0 and out.grip is None
    assert not a.update({S.HAND: I(S.HAND, 6, valid=False)}, 6).stop


def test_automatic_stops_at_once_for_phone_eyes_and_keyboard():
    for source in (S.PHONE, S.EYES):
        a = automatic()
        assert a.update({source: I(source, 2, stop=True)}, 2).stop and not a.automatic
    a = automatic()
    a.stop("keyboard stop")
    assert a.update({}, 2).stop and not a.automatic
    a = automatic()
    a.set_active(S.PHONE)
    assert a.update({}, 2).stop and not a.automatic


def test_automatic_fist_must_be_held():
    a = automatic()
    fist = lambda t: a.update({S.HAND: I(S.HAND, t, stop=True)}, t).stop
    assert not fist(2) and not fist(2.35)
    assert not a.update({S.HAND: I(S.HAND, 2.4)}, 2.4).stop
    assert not fist(2.5) and not fist(3.4) and fist(3.55)
    assert a.update({S.HAND: I(S.HAND, 3.6)}, 3.6).stop
