"""Reference motions: where the joints should be at time t, with speed and acceleration."""

from __future__ import annotations

import math

from .model import Arm, Vec, wrap


def min_jerk(t: float, T: float) -> tuple[float, float, float]:
    """The quintic from 0 to 1 that starts and ends at rest, and its two derivatives."""
    if t <= 0:
        return 0.0, 0.0, 0.0
    if t >= T:
        return 1.0, 0.0, 0.0
    u = t / T
    return (u * u * u * (10 - 15 * u + 6 * u * u), 30 * u * u * (1 - u) * (1 - u) / T,
            60 * u * (1 - u) * (1 - 2 * u) / (T * T))


class JointMove:
    """Both joints follow the same time law; the tip follows a curve."""

    def __init__(self, q0: Vec, q1: Vec, T: float):
        if T <= 0:
            raise ValueError("the duration must be positive")
        self.q0, self.T = q0, T
        self.d = (wrap(q1[0] - q0[0]), q1[1] - q0[1])

    def at(self, t: float) -> tuple[Vec, Vec, Vec]:
        s, v, a = min_jerk(t, self.T)
        d = self.d
        return ((self.q0[0] + s * d[0], self.q0[1] + s * d[1]), (v * d[0], v * d[1]), (a * d[0], a * d[1]))


class LineMove:
    """The tip follows a straight line; the joints come from inverse kinematics."""

    MARGIN = 0.02               # stay this fraction of the reach away from the singular circles

    def __init__(self, arm: Arm, p0: Vec, p1: Vec, T: float, elbow_up: bool = True):
        if T <= 0:
            raise ValueError("the duration must be positive")
        self.arm, self.p0, self.p1, self.T, self.up = arm, p0, p1, T, elbow_up
        lo, hi = arm.reach()
        near, far = segment_range(p0, p1)
        pad = self.MARGIN * hi
        if far > hi - pad or near < max(lo, 1e-9) + pad:
            raise ValueError("the straight line leaves the workspace or passes too close to its edge")
        self.last = arm.inverse(*p0, elbow_up)

    def at(self, t: float) -> tuple[Vec, Vec, Vec]:
        s, v, a = min_jerk(t, self.T)
        dx, dy = self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]
        q1, q2 = self.arm.inverse(self.p0[0] + s * dx, self.p0[1] + s * dy, self.up)
        q = (self.last[0] + wrap(q1 - self.last[0]), q2)         # no jump of 2 pi on the way
        self.last = q
        (j11, j12), (j21, j22) = self.arm.jacobian(q)
        det = j11 * j22 - j12 * j21
        inv = lambda x, y: ((j22 * x - j12 * y) / det, (j11 * y - j21 * x) / det)
        dq = inv(v * dx, v * dy)
        # tip acceleration = J q'' + J' q'
        w1, w12 = dq[0], dq[0] + dq[1]
        ex, ey = self.arm.elbow(q)
        fx, fy = self.arm.l2 * math.cos(q[0] + q[1]), self.arm.l2 * math.sin(q[0] + q[1])
        bias = (-ex * w1 * w1 - fx * w12 * w12, -ey * w1 * w1 - fy * w12 * w12)
        return q, dq, inv(a * dx - bias[0], a * dy - bias[1])


def segment_range(p0: Vec, p1: Vec) -> Vec:
    """Smallest and largest distance of a segment's points from the origin."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, -(p0[0] * dx + p0[1] * dy) / L2))
    near = math.sqrt((p0[0] + t * dx) ** 2 + (p0[1] + t * dy) ** 2)
    return near, math.sqrt(max(p0[0] ** 2 + p0[1] ** 2, p1[0] ** 2 + p1[1] ** 2))


def peak_torque(arm: Arm, move, n: int = 200) -> Vec:
    """Largest torque of each drive along the move, from the inverse dynamics."""
    m1 = m2 = 0.0
    for k in range(n + 1):
        t1, t2 = arm.inverse_dynamics(*move.at(move.T * k / n))
        m1, m2 = max(m1, abs(t1)), max(m2, abs(t2))
    return m1, m2


def fastest(arm: Arm, make, use: float = 1.0, lo: float = 0.02, hi: float = 20.0) -> float:
    """Shortest duration for which make(T) needs at most `use` of both torque limits."""
    fits = lambda T: (lambda p: p[0] <= use * arm.tau1 and p[1] <= use * arm.tau2)(peak_torque(arm, make(T)))
    if not fits(hi):
        raise ValueError("the drives cannot even hold the arm along this move")
    if fits(lo):
        return lo
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if fits(mid):
            hi = mid
        else:
            lo = mid
    return hi
