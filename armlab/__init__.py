"""A two-link robot arm: kinematics, dynamics, motions and controllers."""

from .control import CONTROLLERS, Controller, Gains, Run, simulate
from .model import Arm, wrap
from .motion import JointMove, LineMove, fastest, min_jerk, peak_torque, segment_range

__all__ = ["Arm", "wrap", "JointMove", "LineMove", "fastest", "min_jerk", "peak_torque", "segment_range",
           "CONTROLLERS", "Controller", "Gains", "Run", "simulate"]
