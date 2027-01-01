"""Offscreen simulation of a robot arm on a fixed stand.

Control is about the stand: left/right turns the arm, forward/back changes its
reach, up/down its height. So every direction works everywhere. The arm uses
velocity servos. MuJoCo integrates contacts, gravity and free objects.
The electromagnet pulls an upright canister that is close below its face and
holds it with a weld once they touch. Switching the coil off releases it. A
stop brakes the servos, cancels the sequence and keeps the coil as it was, so
a held canister is not dropped.

When a person has carried one canister into the box, the arm has learned that
movement. start_repeat() then repeats it for every canister, and replaces the
box and canisters when the counting sensor sees an empty table.

Use status for action feedback and busy for assisted motion. Input freshness
and active source selection belong to the arbiter.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco as mj
import numpy as np

from tricontrol.contracts import ControlIntent, RobotState, Source
from .counter import CountingSensor
from .teach import Teacher, fit
from .scene import BIN, BIN_FLOOR, BIN_HALF, CANS, CAN_HALF, CAN_RADIUS, ROOM, scene_xml

# Servo order: turn, shoulder, elbow, wrist.
MAX_SPEED = np.array([2.0, 2.4, 3.0, 3.0])
MAX_ACCEL = np.array([9., 12., 18., 18.])
BRAKE = MAX_SPEED / .08
# Electromagnet. Range is measured from the face to the canister's top.
RANGE_SIDE, RANGE_DOWN = .035, .045
COIL_S = .15                        # time to switch fully on or off
POWER_ON, POWER_OFF = .6, .3
PULL_RATE, MAX_PULL = 22., 9.       # 1/s, newton
FACE = .0565                        # height of the face above the tcp
CARRY_Z = .818
ARM = slice(0, 4)
# Arm geometry, matching robot.xml.
SHOULDER_Z, UPPER_ARM, FOREARM, HAND = .72, .55, .52, .183
# Where the magnet may go: turn, distance from the stand, height. Equal to the left and right,
# above the benches, and short of a fully straight elbow.
REACH_LOW, REACH_HIGH = np.array([-1.9, .34, .574]), np.array([1.9, .88, 1.0])
# Full speed in m/s: sideways along the arc, reach, height.
HAND_SPEED, HAND_ACCEL, EDGE_BRAKE = np.array([.45, .32, .28]), 2.5, .5
# Assisted motion limits in the same order.
PATH_SPEED, PATH_ACCEL = np.array([1.5, .45, .34]), np.array([4., 1.6, 1.6])
# Places in the box, best first. The later ones are for when a person left one in an odd place.
SLOTS = [(0, 0), (-.145, 0), (.145, 0)] + [(x, y) for y in (0, -.095, .095) for x in (-.195, -.07, .07, .195)]
BOX_PAUSE = 1.5                     # s to look at a full box before the next one
LABELS = {"coral": "Red", "blue": "Blue", "yellow": "Yellow"}
# Eyes and the phone may use drive and turn; they mean the same as reach and side.
AXES = ("drive", "turn", "arm_x", "arm_y", "arm_z")


@dataclass
class _Action:
    placing: bool
    name: str = ""
    stage: str = "braking"
    target: np.ndarray | None = None
    start: np.ndarray | None = None
    goal: np.ndarray | None = None
    elapsed: float = 0.
    duration: float = 0.
    route: np.ndarray | None = None


def _reach(x, y, z):
    """A point as (turn, distance, height) about the stand."""
    return np.array([math.atan2(y, x), math.hypot(x, y), z])


def _reachable(reach):
    return bool(np.all(reach >= REACH_LOW-1e-6) and np.all(reach <= REACH_HIGH+1e-6))


def _joints(reach):
    """Joint angles for a magnet that points straight down, with the elbow up."""
    turn, distance, z = reach
    drop = SHOULDER_Z - (z+HAND)
    a, b = UPPER_ARM, FOREARM
    cosine = (distance**2 + drop**2 - a*a - b*b) / (2*a*b)
    elbow = math.acos(min(.995, max(-.85, cosine)))
    shoulder = math.atan2(drop, distance) - math.atan2(b*math.sin(elbow), a+b*math.cos(elbow))
    return np.array([turn, shoulder, elbow, -shoulder-elbow])


class RobotSim:
    def __init__(self, seed=0):
        self.model = mj.MjModel.from_xml_string(scene_xml(seed))
        self.data = mj.MjData(self.model)
        self._renderer = None
        self._tip = self.data.site("tcp")
        self._floor_id = self.model.geom("bin_floor").id
        self._can_ids = {name: self.model.geom(name).id for name in CANS}
        self._limits = self.model.jnt_range[ARM].copy()
        self._can = {name: self.data.body(name) for name in CANS}
        self._start = self.data.qpos.copy()
        self.sensor = None
        self.teacher = Teacher()
        self.target = None      # the study asks for one canister; the distances then point to it
        self.learned = False    # set when a new movement is ready; the app clears it
        self.reset()

    def start_repeat(self) -> bool:
        """Repeat the learned movement until a stop. Returns False if nothing was learned."""
        if self.teacher.path is None:
            return False
        self.teacher.forget()
        self.repeating, self.repeats, self._misses, self._wait = True, 0, 0, None
        return True

    def stop_repeat(self):
        self.repeating = False

    def _next_repeat(self):
        """Choose what to do after each finished action while repeating."""
        if self._misses > 2:
            self.repeating = False
            self.status = "Repeat stopped: cannot pick up"
        elif self._holding:
            self._action = _Action(placing=True)
        elif self.sensor.counts.table and any(self._can_pick(n) for n in CANS):
            self._action = _Action(placing=False)
            self._wait = None
        elif self._wait is None:
            # Move out of the sensor's view so that it can check the box.
            self._action = _Action(placing=False, stage="home")
            self._wait = self.data.time + 60
        elif self._wait - self.data.time > 30:
            self._wait = self.data.time + BOX_PAUSE
        elif self.data.time >= self._wait:
            self.sensor.box_finished()
            self._new_canisters("new box")
            self.status = "New box"

    def _can_pick(self, name):
        return not self._in_bin(name) and _reachable(_reach(*self._can[name].xpos))

    def _new_canisters(self, event):
        """Put all canisters back on the table; the arm stays where it is."""
        d = self.data
        d.qpos[ARM.stop:] = self._start[ARM.stop:]
        d.qvel[ARM.stop:] = 0.
        d.xfrc_applied[:] = 0.
        d.eq_active[:] = False
        self._holding = self._wait = None
        mj.mj_forward(self.model, d)
        self.sensor.restart(event)

    def reset(self) -> RobotState:
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[ARM] = _joints(_reach(.465, 0., CARRY_Z))
        self._speed = np.zeros(4)
        self._hand = None       # commanded hand position during manual control
        self._hand_speed = np.zeros(3)
        self._power = self._power_target = 0.
        self._active = Source.PHONE
        self._stop = None
        self._holding = None
        self._action = None
        self.status = "Ready"
        self.repeating, self.repeats, self._misses, self._wait = False, 0, 0, None
        self.teacher.forget()
        mj.mj_forward(self.model, self.data)
        if self.sensor is None:
            self.sensor = CountingSensor(self.model, self.data)
        else:
            self.sensor.restart("new round")
        return self._state()

    @property
    def busy(self) -> bool:
        return self._action is not None

    def measure(self) -> tuple[str, str]:
        """Hand position and distance to the next target, in whole millimetres.

        X is forward, Y is left and Z is the magnet's height above the floor. The distances match the
        controls: left/right along the arc of the turning arm, out/in for reach, and up/down.
        """
        x, y, z = (round(1000*v) for v in self._tip.xpos)
        z += round(1000*FACE)
        where = f"X {x}  Y {y}  Z {z} mm   Magnet {'ON' if self._power >= POWER_ON else 'OFF'}"
        if self.repeating:
            return where, f"Your movement repeated: {self.repeats}"
        if self._holding:
            name, point = "Bin", np.array([*BIN, BIN_FLOOR+CAN_HALF+.026])
        else:
            left = [n for n in CANS if not self._in_bin(n)]
            if not left:
                return where, "All delivered"
            if self.target in left:
                left = [self.target]
            name = self._nearest(left)
            point, name = self._can[name].xpos, LABELS[name]
        if not self._holding and self._attracts(self._nearest(left)):
            return where, f"{name}: PINCH NOW"
        now, goal = _reach(*self._tip.xpos), _reach(*point)
        gap = goal - now
        gap[0] = (goal[0]-now[0]) * goal[1]
        parts = [f"{round(1000*abs(v))} {a if v > 0 else b}" for v, a, b in
                 zip(gap, ("left", "out", "up"), ("right", "in", "down"))]
        return where, f"{name}: " + "  ".join(parts) + " mm"

    def _nearest(self, names):
        return min(names, key=lambda n: np.linalg.norm(self._can[n].xpos-self._tip.xpos))

    def _in_bin(self, name):
        p = self._can[name].xpos
        return (name != self._holding and
                all(abs(p[i]-BIN[i]) <= BIN_HALF[i]-CAN_RADIUS+.001 for i in (0, 1))
                and abs(p[2] - BIN_FLOOR - CAN_HALF) < .012)

    def in_box(self, name):
        return name != self._holding and self._came_to_rest_in_box(name)

    def _came_to_rest_in_box(self, name):
        p = self._can[name].xpos
        return (all(abs(p[i]-BIN[i]) <= BIN_HALF[i] for i in (0, 1)) and p[2] < BIN_FLOOR+CAN_HALF+.02
                and np.linalg.norm(self._can[name].cvel) < .05)

    def _contacts(self, geom):
        return {b if a == geom else a for a, b in self.data.contact.geom
                if a == geom or b == geom}

    def _state(self):
        d = self.data
        on_floor = self._contacts(self._floor_id)
        delivered = sum(1 for name in CANS if self._can_ids[name] in on_floor and self._in_bin(name)
                        and np.linalg.norm(self._can[name].cvel) < .05)
        return RobotState(d.time, (0., 0., 0.),
                          tuple(map(float, self._tip.xpos)), self._power,
                          self._holding, delivered, self._stop is not None, self._stop, self._active)

    def _choose(self, action):
        if action.placing:
            targets = [(self._holding, np.array([BIN[0]+dx, BIN[1]+dy, BIN_FLOOR+CAN_HALF+.026]))
                       for dx, dy in SLOTS]
            targets = [(name, p) for name, p in targets if not any(
                self._in_bin(other) and np.linalg.norm(p[:2]-body.xpos[:2]) < .11
                for other, body in self._can.items())]
        else:
            targets = [(name, body.xpos.copy()) for name, body in self._can.items()
                       if not self._in_bin(name)]
            targets.sort(key=lambda t: np.linalg.norm(t[1]-self._tip.xpos))
        for name, point in targets:
            target = _reach(*point)
            if _reachable(target):
                action.name = name
                action.target = target
                return True
        self.status = "Bin out of reach or full" if action.placing else "No object in reach"
        self._action = None
        return False

    def _segment(self, a, stage):
        a.stage, a.elapsed = stage, 0.
        a.start = self._hand_reach()
        if stage == "home":
            a.target = _reach(.465, 0., CARRY_Z)
        a.goal = a.start.copy() if stage == "raise" else a.target.copy()
        if stage in ("raise", "swing", "lift"):
            a.goal[2] = CARRY_Z
        a.route = None
        if stage == "swing" and a.placing and self.repeating:
            a.route = fit(self.teacher.path, a.start, a.goal, CARRY_Z, REACH_LOW, REACH_HIGH)
        if stage == "raise" and not a.placing:
            self._power_target = 0.
        if stage == "grasp":
            self._power_target = 0. if a.placing else 1.
        # Max derivatives of the unit quintic are 1.875 and 10/sqrt(3).
        delta = abs(a.goal - a.start)
        if a.route is not None:
            # Speed limit for the fastest part of the path.
            delta = 1.3*np.max(abs(np.diff(a.route, axis=0)), axis=0)*(len(a.route)-1)
        a.duration = max(.15, np.max(1.9*delta/PATH_SPEED), math.sqrt(np.max(6*delta/PATH_ACCEL)))
        verb = "Placing" if a.placing else "Picking"
        self.status = "Checking the box" if stage == "home" or not a.name else f"{verb} {a.name} · {stage}"

    def _assist(self, dt):
        a = self._action
        speed = np.zeros(4)
        if a.stage == "home" and a.start is None:
            if np.any(self._speed):
                return speed
            self._segment(a, "raise")
        if a.stage == "braking":
            if np.any(self._speed) or not self._choose(a):
                return speed
            self._segment(a, "raise")
        a.elapsed += dt
        u = min(1., a.elapsed/a.duration)
        progress = u**3 * (10 + u*(-15 + 6*u))
        point = a.start + (a.goal-a.start) * progress
        if a.route is not None:
            at = progress*(len(a.route)-1)
            i = min(int(at), len(a.route)-2)
            point = a.route[i] + (at-i)*(a.route[i+1]-a.route[i])
        speed = (_joints(point)-self.data.qpos[ARM])/dt
        if a.elapsed > a.duration + 1.5:
            self.status = "Grasp missed" if a.stage == "grasp" else "Action timed out"
            self._action = None
            self._misses += 1
            self._power_target = 0. if not self._holding else 1.
        elif u == 1. and np.max(abs(speed)) < .001:
            if a.stage == "raise" and (a.placing or self._power == 0.):
                self._segment(a, "swing" if a.name else "home")
            elif a.stage == "swing":
                self._segment(a, "lower")
            elif a.stage == "lower":
                self._segment(a, "grasp")
            elif a.stage == "grasp":
                done = self._power == 0. if a.placing else self._holding == a.name
                if done:
                    self._segment(a, "lift")
            elif a.stage == "home":
                self._action = None
            elif a.stage == "lift":
                self._action = None
                self._misses = 0
                self.repeats += a.placing and self.repeating
                self.status = f"{'Placed' if a.placing else 'Holding'} {a.name}"
        return speed

    def _hand_reach(self):
        """Present magnet position about the stand, from the joint angles."""
        turn, shoulder, elbow, _ = self.data.qpos[ARM]
        return np.array([turn, UPPER_ARM*math.cos(shoulder) + FOREARM*math.cos(shoulder+elbow),
                         SHOULDER_Z - UPPER_ARM*math.sin(shoulder) - FOREARM*math.sin(shoulder+elbow) - HAND])

    def _manual(self, axes, dt):
        """Move the magnet sideways around the stand, in or out, and up or down."""
        if self._hand is None:
            self._hand, self._hand_speed = self._hand_reach(), np.zeros(3)
        drive, turn, arm_x, arm_y, arm_z = axes
        command = np.clip([turn+arm_y, drive+arm_x, arm_z], -1., 1.)
        # Small commands give millimetre steps; full commands keep the full speed.
        wanted = command*(.25 + .75*command**2)*HAND_SPEED
        self._hand_speed += np.clip(wanted-self._hand_speed, -HAND_ACCEL*dt, HAND_ACCEL*dt)
        # Brake gently before the edge of reach.
        scale = np.array([self._hand[1], 1., 1.])
        gap = np.where(self._hand_speed > 0, REACH_HIGH-self._hand, self._hand-REACH_LOW)*scale
        cap = np.sqrt(2*EDGE_BRAKE*np.maximum(gap, 0.))
        self._hand_speed = np.clip(self._hand_speed, -cap, cap)
        before = _joints(self._hand)
        self._hand = np.clip(self._hand + self._hand_speed/scale*dt, REACH_LOW, REACH_HIGH)
        # Feed the path speed forward and remove any remaining error without overshoot.
        error = before - self.data.qpos[ARM]
        catch_up = np.minimum(abs(error)/dt, .7*np.sqrt(2*MAX_ACCEL*abs(error)))
        return (_joints(self._hand)-before)/dt + np.copysign(catch_up, error)

    def _servo(self, speed, dt):
        q = self.data.qpos[ARM]
        if self._stop:
            speed = np.zeros(4)
        # Discrete braking envelope, including one sample of reaction time.
        gap = np.where(speed > 0, self._limits[:, 1]-q, q-self._limits[:, 0])
        cap = np.sqrt(2*MAX_ACCEL*np.maximum(gap, 0.) + (.5*MAX_ACCEL*dt)**2) - .5*MAX_ACCEL*dt
        speed = np.clip(np.clip(speed, -cap, cap), -MAX_SPEED, MAX_SPEED)
        delta = (BRAKE if self._stop else MAX_ACCEL)*dt
        self._speed += np.clip(speed-self._speed, -delta, delta)
        return np.clip(q + dt*self._speed, *self._limits.T), self._speed.copy()

    def _magnet(self, dt):
        """Ramp the coil, pull in a nearby canister, hold it on contact and drop it when off."""
        d, m = self.data, self.model
        d.xfrc_applied[:] = 0.
        self._power += float(np.clip(self._power_target-self._power, -dt/COIL_S, dt/COIL_S))
        on = self._power >= POWER_ON
        m.geom("status_ring").matid = m.material("halt" if self._stop else "go").id
        m.geom("magnet_light").matid = m.material("lamp" if on else "slate").id
        m.geom("magnet_field").rgba[3] = .22 if on and not self._holding else 0.
        if self._holding:
            if self._power < POWER_OFF:
                d.eq_active[m.equality(self._holding).id] = False
                self.status = f"Released {LABELS[self._holding].lower()}"
                self._holding = None
            return
        if self._stop or not on:
            return
        near = [n for n in CANS if (not self._action or n == self._action.name) and self._attracts(n)]
        if not near:
            return
        name = min(near, key=lambda n: np.linalg.norm(self._can[n].xpos-self._tip.xpos))
        obj = self._can[name]
        gap = self._tip.xpos - obj.xpos
        if np.linalg.norm(gap) < .002:
            wrist, eq = d.body("wrist"), m.equality(name)
            eq.data[3:6] = wrist.xmat.reshape(3, 3).T @ (obj.xpos-wrist.xpos)
            inverse = np.empty(4)
            mj.mju_negQuat(inverse, wrist.xquat)
            mj.mju_mulQuat(eq.data[6:10], inverse, obj.xquat)
            d.eq_active[eq.id] = True
            self._holding = name
            self.status = f"Holding {LABELS[name].lower()}"
            return
        # Damped pull towards the face, limited like a real magnet.
        mass = m.body_mass[obj.id]
        speed = d.joint(m.body(name).jntadr[0]).qvel[:3]
        pull = mass*(PULL_RATE**2*gap - 2*PULL_RATE*speed)
        pull *= min(1., MAX_PULL/max(1e-9, np.linalg.norm(pull)))
        d.xfrc_applied[obj.id, :3] = pull - mass*m.opt.gravity

    def _attracts(self, name):
        """A canister is in range when it is upright and close below the face."""
        gap = self._can[name].xpos - self._tip.xpos
        return (np.linalg.norm(gap[:2]) <= RANGE_SIDE and -RANGE_DOWN <= gap[2] <= .004
                and self._can[name].xmat[8] > .9)

    def step(self, intent: ControlIntent | None, dt: float) -> RobotState:
        if not math.isfinite(dt) or dt < 0.:
            raise ValueError("dt must be finite and nonnegative")
        axes = np.zeros(5)
        if intent is not None:
            self._active = intent.source
            axes = np.array([getattr(intent, key) for key in AXES], dtype=float)
            grip = intent.grip
            invalid = (not intent.valid or not math.isfinite(intent.stamp)
                       or not np.isfinite(axes).all() or grip is not None and not math.isfinite(grip))
            if intent.stop or invalid:
                self._stop = "Invalid intent" if invalid else f"Stop from {intent.source.value}"
                self._action = None
                self.repeating = False
                self._power_target = 1. if self._holding else 0.
                self.status = self._stop
            elif intent.resume:
                self._stop = None
                self.status = "Ready"
            if not self._stop and not self.busy and not self.repeating:
                if intent.confirm:
                    self._action = _Action(placing=bool(self._holding))
                elif grip is not None:
                    self._power_target = float(np.clip(grip, 0., 1.))
            axes = np.clip(axes, -1., 1.)
        m, d = self.model, self.data
        if dt == 0:
            return self._state()
        step_size = m.opt.timestep
        # Equal substeps avoid tiny remainders with irregular dashboard timing.
        count = math.ceil(dt/step_size)
        h = dt/count
        try:
            m.opt.timestep = h
            for _ in range(count):
                if self.repeating and not self.busy and not self._stop:
                    self._next_repeat()
                if self._stop:
                    speed, self._hand = np.zeros(4), None
                elif self.busy or self.repeating:
                    speed, self._hand = self._assist(h) if self.busy else np.zeros(4), None
                else:
                    speed = self._manual(axes, h)
                pos, vel = self._servo(speed, h)
                mj.mj_step(m, d)
                # Ideal servo boundary conditions. Free bodies retain the solver result.
                d.qpos[ARM], d.qvel[ARM] = pos, vel
                mj.mj_forward(m, d)
                held = self._holding
                self._magnet(h)
                self.sensor.update()
                if not self.repeating and self.teacher.observe(
                        d.time, self._holding, held, _reach(*self._tip.xpos), self._came_to_rest_in_box):
                    self.learned = True
                    self.status = "Movement learned"
        finally:
            m.opt.timestep = step_size
        return self._state()

    def render(self, camera: str, width: int, height: int) -> np.ndarray:
        if camera not in ("follow", "gripper", "overview") or width < 1 or height < 1:
            raise ValueError("Expected follow, gripper or overview and positive dimensions")
        if self._renderer is None:
            self._renderer = _Offscreen(self.model)
        return self._renderer.render(self.model, self.data, camera, width, height)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class _Offscreen:
    """Share one framebuffer across the dashboard's differently sized views."""

    def __init__(self, model):
        self.gl = mj.GLContext(model.vis.global_.offwidth, model.vis.global_.offheight)
        self.gl.make_current()
        self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.scene = mj.MjvScene(model, maxgeom=512)
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FIXED

    def render(self, model, data, name, width, height):
        self.gl.make_current()
        ctx = self.context
        if width > ctx.offWidth or height > ctx.offHeight:
            mj.mjr_resizeOffscreen(max(width, ctx.offWidth), max(height, ctx.offHeight), ctx)
        self.camera.fixedcamid = model.camera(name).id
        opts = mj.MjvOption()
        # Cut away any wall between the chase camera and the base. Hide the
        # mast and links in the wrist view when the arm folds back on itself.
        opts.geomgroup[:] = 1
        opts.geomgroup[5] = name != "gripper"
        if name == "follow":
            for axis, limit in enumerate(ROOM):
                offset = data.camera(name).xpos[axis]
                if abs(offset) > limit-.12:
                    opts.geomgroup[1 + 2*axis + int(offset > 0)] = 0
        rect = mj.MjrRect(0, 0, width, height)
        mj.mjv_updateScene(model, data, opts, None, self.camera, mj.mjtCatBit.mjCAT_ALL, self.scene)
        mj.mjr_render(rect, self.scene, ctx)
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        mj.mjr_readPixels(rgb, None, rect, ctx)
        return rgb[::-1].copy()

    def close(self):
        self.gl.make_current()
        self.context.free()
        self.gl.free()
