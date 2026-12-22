"""Controllers, and a simulation in which they run at a fixed rate like on a real drive."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .model import Arm, Vec

CONTROLLERS = ("pd", "pid", "pd+gravity", "computed-torque", "computed-torque+i")


@dataclass(frozen=True)
class Gains:
    """Gains as bandwidth w (rad/s): p = w^2, d = 2 w (critical damping), i = w^3 / 5.

    The computed-torque controllers use them as they are, because they have already divided
    out the inertia. The others multiply them by the arm's own inertia at q2 = 90 deg, so
    that all controllers have the same nominal stiffness.
    """
    p: float
    d: float
    i: float

    @staticmethod
    def bandwidth(w: float, kp: float = 1.0, ki: float = 1.0, kd: float = 1.0) -> "Gains":
        if w <= 0:
            raise ValueError("the bandwidth must be positive")
        return Gains(kp * w * w, kd * 2 * w, ki * w ** 3 / 5)


class Controller:
    """model: the arm as the controller believes it is (its payload may be wrong)."""

    def __init__(self, kind: str, model: Arm, gains: Gains):
        if kind not in CONTROLLERS:
            raise ValueError(f"unknown controller {kind!r}; use one of {', '.join(CONTROLLERS)}")
        self.kind, self.model, self.k = kind, model, gains
        self.sum = [0.0, 0.0]
        m11, _, m22 = model.mass_matrix((0.0, math.pi / 2))
        self.scale = (m11, m22)

    def torque(self, q: Vec, dq: Vec, ref: tuple[Vec, Vec, Vec], dt: float) -> Vec:
        qd, vd, ad = ref
        e = (qd[0] - q[0], qd[1] - q[1])
        de = (vd[0] - dq[0], vd[1] - dq[1])
        k, limit = self.k, (self.model.tau1, self.model.tau2)
        if self.kind.startswith("computed-torque"):
            acc = [ad[i] + k.d * de[i] + k.p * e[i] for i in (0, 1)]
            if self.kind == "computed-torque+i":
                acc = [acc[i] + k.i * self.sum[i] for i in (0, 1)]
            out = self.model.inverse_dynamics(q, dq, acc)
            for i in (0, 1):
                if abs(out[i]) < limit[i] or out[i] * e[i] < 0:
                    self.sum[i] += e[i] * dt
        else:
            out = [self.scale[i] * (k.p * e[i] + k.d * de[i]) for i in (0, 1)]
            if self.kind == "pd+gravity":
                g = self.model.gravity(q)
                out = [out[0] + g[0], out[1] + g[1]]
            if self.kind == "pid":
                for i in (0, 1):
                    total = out[i] + self.scale[i] * k.i * (self.sum[i] + e[i] * dt)
                    if abs(total) < limit[i] or total * e[i] < 0:       # anti-windup: don't push further into the limit
                        self.sum[i] += e[i] * dt
                    out[i] += self.scale[i] * k.i * self.sum[i]
        return tuple(max(-limit[i], min(limit[i], out[i])) for i in (0, 1))


@dataclass
class Run:
    t: list[float] = field(default_factory=list)
    q: list[Vec] = field(default_factory=list)
    ref: list[Vec] = field(default_factory=list)
    tau: list[Vec] = field(default_factory=list)
    error: list[float] = field(default_factory=list)        # distance of the tip from where it should be, m
    move_time: float = 0.0
    saturated: float = 0.0                                  # share of the time with a drive at its limit

    @property
    def max_error(self) -> float:
        return max(self.error)

    @property
    def rms_error(self) -> float:
        return math.sqrt(sum(e * e for e in self.error) / len(self.error))

    @property
    def final_error(self) -> float:
        return self.error[-1]

    def settling_time(self, tol: float = 0.001) -> float | None:
        """Time after the end of the move until the tip stays within tol; None if it never does."""
        last = -1
        for k, e in enumerate(self.error):
            if e > tol:
                last = k
        if last == len(self.error) - 1:
            return None
        return max(0.0, self.t[last + 1] - self.move_time) if last >= 0 else 0.0


def simulate(arm: Arm, controller: Controller, move, hold: float = 0.5, rate: float = 1000.0,
             q0: Vec | None = None, dq0: Vec = (0.0, 0.0)) -> Run:
    """Run the move and hold the end position. The controller runs `rate` times a second and
    its torque is constant in between; the arm is integrated in steps of at most 1 ms."""
    if rate <= 0:
        raise ValueError("the control rate must be positive")
    dt = 1.0 / rate
    sub = max(1, math.ceil(dt / 0.001 - 1e-9))
    run = Run(move_time=move.T)
    q, dq = move.at(0.0)[0] if q0 is None else q0, dq0
    n = math.ceil((move.T + hold) * rate - 1e-9)
    full = 0
    for k in range(n + 1):
        t = k * dt
        ref = move.at(t)
        tau = controller.torque(q, dq, ref, dt)
        full += abs(tau[0]) >= arm.tau1 or abs(tau[1]) >= arm.tau2
        (x, y), (xr, yr) = arm.tip(q), arm.tip(ref[0])
        run.t.append(t)
        run.q.append(q)
        run.ref.append(ref[0])
        run.tau.append(tau)
        run.error.append(math.sqrt((x - xr) ** 2 + (y - yr) ** 2))
        for _ in range(sub):
            q, dq = arm.step(q, dq, tau, dt / sub)
    run.saturated = full / (n + 1)
    return run
