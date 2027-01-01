"""Shared types. Every input device produces ControlIntent; only the arbiter talks to the robot."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Source(str, Enum):
    HAND = "hand"
    EYES = "eyes"
    PHONE = "phone"


@dataclass(frozen=True)
class ControlIntent:
    """All axes are in [-1, 1]. `stamp` is time.monotonic() when the input was observed."""

    source: Source
    stamp: float
    valid: bool = True          # False: face/hand lost or phone disconnected
    stop: bool = False          # honoured from every source, active or not
    drive: float = 0.0          # + forward
    turn: float = 0.0           # + left (counter-clockwise)
    arm_x: float = 0.0          # gripper velocity, + away from the robot
    arm_y: float = 0.0          # + left
    arm_z: float = 0.0          # + up
    grip: float | None = None   # 0 open, 1 closed, None keep current
    confirm: bool = False       # one-shot event: assisted pick or place
    resume: bool = False        # one-shot event: leave the stopped state
    repeat: bool = False        # one-shot event: start or stop repeating the learned movement


@dataclass(frozen=True)
class RobotState:
    time: float
    base_pose: tuple[float, float, float]   # x, y, yaw
    gripper_pos: tuple[float, float, float]
    grip: float
    holding: str | None
    delivered: int
    stopped: bool
    stop_reason: str | None
    active: Source
