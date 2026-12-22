"""A two-link arm in a vertical plane: kinematics and rigid-body dynamics.

Joint 1 is at the origin. q1 is measured from the horizontal x axis, q2 from the
direction of link 1 (q2 = 0 is a straight arm). SI units: m, kg, rad, N·m.

Everything is plain Python with no dependencies, so that the browser version
(assets/js/calc-arm.js on tunasahin.com) can be a line-by-line port.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Vec = tuple[float, float]


@dataclass(frozen=True)
class Arm:
    l1: float = 0.40            # link lengths
    l2: float = 0.30
    m1: float = 3.0             # link masses
    m2: float = 2.0
    c1: float = 0.20            # joint to centre of mass, along the link
    c2: float = 0.15
    i1: float = 0.040           # inertia about the centre of mass
    i2: float = 0.015
    payload: float = 0.0        # point mass at the tip
    b1: float = 0.30            # viscous friction, N·m·s/rad
    b2: float = 0.15
    fc1: float = 0.0            # Coulomb friction, N·m (smoothed near zero speed)
    fc2: float = 0.0
    tau1: float = 60.0          # torque limits of the drives
    tau2: float = 25.0
    g: float = 9.81

    def __post_init__(self):
        if min(self.l1, self.l2) <= 0 or min(self.m1, self.m2) <= 0:
            raise ValueError("link lengths and masses must be positive")
        if min(self.payload, self.i1, self.i2, self.b1, self.b2, self.fc1, self.fc2) < 0:
            raise ValueError("payload, inertia and friction cannot be negative")
        if min(self.tau1, self.tau2) <= 0:
            raise ValueError("torque limits must be positive")

    # --- kinematics -----------------------------------------------------------------

    def elbow(self, q: Vec) -> Vec:
        return self.l1 * math.cos(q[0]), self.l1 * math.sin(q[0])

    def tip(self, q: Vec) -> Vec:
        ex, ey = self.elbow(q)
        return ex + self.l2 * math.cos(q[0] + q[1]), ey + self.l2 * math.sin(q[0] + q[1])

    def jacobian(self, q: Vec) -> tuple[Vec, Vec]:
        """d(tip)/dq as two rows."""
        s1, c1 = math.sin(q[0]), math.cos(q[0])
        s12, c12 = math.sin(q[0] + q[1]), math.cos(q[0] + q[1])
        return ((-self.l1 * s1 - self.l2 * s12, -self.l2 * s12), (self.l1 * c1 + self.l2 * c12, self.l2 * c12))

    def reach(self) -> Vec:
        """Smallest and largest distance of the tip from joint 1."""
        return abs(self.l1 - self.l2), self.l1 + self.l2

    def inverse(self, x: float, y: float, elbow_up: bool = True) -> Vec:
        """Joint angles that put the tip at (x, y). Raises ValueError out of reach.

        elbow_up: the elbow is on the left of the line from joint 1 to the tip (above
        it when the arm reaches to the right), which means q2 <= 0.
        """
        r2 = x * x + y * y
        lo, hi = self.reach()
        r = math.sqrt(r2)
        if r > hi + 1e-12 or r < lo - 1e-12:
            raise ValueError(f"({x:.3f}, {y:.3f}) is {r:.3f} m away; the arm reaches {lo:.3f} to {hi:.3f} m")
        c = (r2 - self.l1 ** 2 - self.l2 ** 2) / (2 * self.l1 * self.l2)
        q2 = math.acos(max(-1.0, min(1.0, c)))
        if elbow_up:
            q2 = -q2
        q1 = math.atan2(y, x) - math.atan2(self.l2 * math.sin(q2), self.l1 + self.l2 * math.cos(q2))
        return wrap(q1), q2

    # --- dynamics: M(q) q'' + C(q, q') q' + G(q) + friction = tau --------------------

    def _constants(self) -> tuple[float, float, float]:
        mp = self.payload
        a1 = (self.i1 + self.m1 * self.c1 ** 2 + self.i2 + self.m2 * (self.l1 ** 2 + self.c2 ** 2)
              + mp * (self.l1 ** 2 + self.l2 ** 2))
        a2 = self.m2 * self.l1 * self.c2 + mp * self.l1 * self.l2
        a3 = self.i2 + self.m2 * self.c2 ** 2 + mp * self.l2 ** 2
        return a1, a2, a3

    def mass_matrix(self, q: Vec) -> tuple[float, float, float]:
        """(M11, M12, M22); the matrix is symmetric."""
        a1, a2, a3 = self._constants()
        c = math.cos(q[1])
        return a1 + 2 * a2 * c, a3 + a2 * c, a3

    def coriolis_matrix(self, q: Vec, dq: Vec) -> tuple[Vec, Vec]:
        """Christoffel form, so that dM/dt - 2C is skew-symmetric."""
        h = -self._constants()[1] * math.sin(q[1])
        return (h * dq[1], h * (dq[0] + dq[1])), (-h * dq[0], 0.0)

    def gravity(self, q: Vec) -> Vec:
        c1, c12 = math.cos(q[0]), math.cos(q[0] + q[1])
        g2 = self.g * (self.m2 * self.c2 + self.payload * self.l2) * c12
        return self.g * (self.m1 * self.c1 + (self.m2 + self.payload) * self.l1) * c1 + g2, g2

    def friction(self, dq: Vec) -> Vec:
        return (self.b1 * dq[0] + self.fc1 * math.tanh(dq[0] / 0.01),
                self.b2 * dq[1] + self.fc2 * math.tanh(dq[1] / 0.01))

    def inverse_dynamics(self, q: Vec, dq: Vec, ddq: Vec) -> Vec:
        """Torques that give the accelerations ddq."""
        m11, m12, m22 = self.mass_matrix(q)
        (c11, c12), (c21, _) = self.coriolis_matrix(q, dq)
        g1, g2 = self.gravity(q)
        f1, f2 = self.friction(dq)
        return (m11 * ddq[0] + m12 * ddq[1] + c11 * dq[0] + c12 * dq[1] + g1 + f1,
                m12 * ddq[0] + m22 * ddq[1] + c21 * dq[0] + g2 + f2)

    def acceleration(self, q: Vec, dq: Vec, tau: Vec) -> Vec:
        """Forward dynamics: joint accelerations under the torques tau."""
        m11, m12, m22 = self.mass_matrix(q)
        n1, n2 = self.inverse_dynamics(q, dq, (0.0, 0.0))
        r1, r2 = tau[0] - n1, tau[1] - n2
        det = m11 * m22 - m12 * m12
        return (m22 * r1 - m12 * r2) / det, (m11 * r2 - m12 * r1) / det

    def energy(self, q: Vec, dq: Vec) -> tuple[float, float]:
        """Kinetic and potential energy, J (potential is zero for a horizontal arm)."""
        m11, m12, m22 = self.mass_matrix(q)
        kin = 0.5 * (m11 * dq[0] ** 2 + 2 * m12 * dq[0] * dq[1] + m22 * dq[1] ** 2)
        s1, s12 = math.sin(q[0]), math.sin(q[0] + q[1])
        pot = self.g * ((self.m1 * self.c1 + (self.m2 + self.payload) * self.l1) * s1
                        + (self.m2 * self.c2 + self.payload * self.l2) * s12)
        return kin, pot

    def step(self, q: Vec, dq: Vec, tau: Vec, dt: float) -> tuple[Vec, Vec]:
        """One classical Runge-Kutta step with the torque held constant."""
        a1 = self.acceleration(q, dq, tau)
        q2, v2 = _axpy(q, dq, dt / 2), _axpy(dq, a1, dt / 2)
        a2 = self.acceleration(q2, v2, tau)
        q3, v3 = _axpy(q, v2, dt / 2), _axpy(dq, a2, dt / 2)
        a3 = self.acceleration(q3, v3, tau)
        q4, v4 = _axpy(q, v3, dt), _axpy(dq, a3, dt)
        a4 = self.acceleration(q4, v4, tau)
        return (tuple(q[i] + dt / 6 * (dq[i] + 2 * v2[i] + 2 * v3[i] + v4[i]) for i in (0, 1)),
                tuple(dq[i] + dt / 6 * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i]) for i in (0, 1)))


def _axpy(a: Vec, b: Vec, s: float) -> Vec:
    return a[0] + s * b[0], a[1] + s * b[1]


def wrap(a: float) -> float:
    """An angle in (-pi, pi]."""
    a = math.fmod(a, 2 * math.pi)
    return a - 2 * math.pi if a > math.pi else a + 2 * math.pi if a <= -math.pi else a
