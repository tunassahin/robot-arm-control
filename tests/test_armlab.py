import math
import random
from dataclasses import replace

import pytest

from armlab import (CONTROLLERS, Arm, Controller, Gains, JointMove, LineMove, fastest, min_jerk, peak_torque,
                    segment_range, simulate, wrap)

ARM = Arm(payload=0.7, fc1=0.4, fc2=0.2)
FREE = Arm(b1=0.0, b2=0.0)                      # no friction: energy is conserved
rng = random.Random(4)


def random_arm():
    u = rng.uniform
    l1, l2 = u(0.1, 1), u(0.1, 1)
    return Arm(l1=l1, l2=l2, m1=u(0.5, 10), m2=u(0.5, 10), c1=u(0.2, 0.8) * l1, c2=u(0.2, 0.8) * l2,
               i1=u(0, 0.5), i2=u(0, 0.5), payload=u(0, 5), b1=u(0, 1), b2=u(0, 1))


def random_state():
    return tuple((rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(3))


# --- kinematics ---------------------------------------------------------------------

def test_inverse_kinematics_undoes_forward_kinematics():
    for _ in range(300):
        arm, q = random_arm(), (rng.uniform(-3.1, 3.1), rng.uniform(-3.1, 3.1))
        x, y = arm.tip(q)
        for up in (True, False):
            back = arm.inverse(x, y, up)
            assert arm.tip(back) == pytest.approx((x, y), abs=1e-7)
            assert (back[1] <= 0) == up or back[1] == 0
        same = arm.inverse(x, y, elbow_up=q[1] <= 0)
        assert (wrap(same[0] - q[0]), same[1] - q[1]) == pytest.approx((0, 0), abs=1e-6)


def test_elbow_up_is_above_the_line_to_the_tip():
    up, down = ARM.inverse(0.5, 0.1, True), ARM.inverse(0.5, 0.1, False)
    assert ARM.elbow(up)[1] > ARM.elbow(down)[1]


def test_out_of_reach_is_refused():
    for p in ((0.71, 0.0), (0.05, 0.05)):
        with pytest.raises(ValueError, match="reaches"):
            ARM.inverse(*p)


def test_jacobian_matches_finite_differences():
    h = 1e-6
    for _ in range(50):
        arm, (q, _, _) = random_arm(), random_state()
        J = arm.jacobian(q)
        for j in (0, 1):
            a, b = list(q), list(q)
            a[j] += h
            b[j] -= h
            (xa, ya), (xb, yb) = arm.tip(a), arm.tip(b)
            assert (J[0][j], J[1][j]) == pytest.approx(((xa - xb) / (2 * h), (ya - yb) / (2 * h)), abs=1e-7)


# --- dynamics -----------------------------------------------------------------------

def lagrangian(arm, q, dq):
    """Written from scratch from the velocities of the bodies, without the mass matrix."""
    v = lambda r1, r2: ((-r1 * math.sin(q[0]) * dq[0] - r2 * math.sin(q[0] + q[1]) * (dq[0] + dq[1])) ** 2
                        + (r1 * math.cos(q[0]) * dq[0] + r2 * math.cos(q[0] + q[1]) * (dq[0] + dq[1])) ** 2)
    kin = 0.5 * (arm.m1 * v(arm.c1, 0) + arm.i1 * dq[0] ** 2 + arm.m2 * v(arm.l1, arm.c2)
                 + arm.i2 * (dq[0] + dq[1]) ** 2 + arm.payload * v(arm.l1, arm.l2))
    y = lambda r1, r2: r1 * math.sin(q[0]) + r2 * math.sin(q[0] + q[1])
    return kin - arm.g * (arm.m1 * y(arm.c1, 0) + arm.m2 * y(arm.l1, arm.c2) + arm.payload * y(arm.l1, arm.l2))


def test_dynamics_match_lagranges_equation_differentiated_numerically():
    """tau = d/dt(dL/dq') - dL/dq, with the time derivative taken along a smooth motion."""
    h = 1e-4
    for _ in range(40):
        arm, (q, dq, ddq) = replace(random_arm(), b1=0.0, b2=0.0), random_state()
        path = lambda t: tuple(q[i] + dq[i] * t + ddq[i] * t * t / 2 for i in (0, 1))
        speed = lambda t: tuple(dq[i] + ddq[i] * t for i in (0, 1))

        def partial(t, i, in_speed):
            a, b = [list(path(t)), list(speed(t))], [list(path(t)), list(speed(t))]
            a[in_speed][i] += h
            b[in_speed][i] -= h
            return (lagrangian(arm, *a) - lagrangian(arm, *b)) / (2 * h)

        tau = [(partial(h, i, 1) - partial(-h, i, 1)) / (2 * h) - partial(0.0, i, 0) for i in (0, 1)]
        got = arm.inverse_dynamics(q, dq, ddq)
        size = max(map(abs, got)) + 1
        assert got == pytest.approx(tau, abs=2e-5 * size)


def test_forward_and_inverse_dynamics_are_inverses():
    for _ in range(100):
        arm, (q, dq, ddq) = random_arm(), random_state()
        assert arm.acceleration(q, dq, arm.inverse_dynamics(q, dq, ddq)) == pytest.approx(ddq, abs=1e-9)


def test_mass_matrix_is_positive_definite_and_gives_the_kinetic_energy():
    for _ in range(100):
        arm, (q, dq, _) = random_arm(), random_state()
        m11, m12, m22 = arm.mass_matrix(q)
        assert m11 > 0 and m11 * m22 - m12 * m12 > 0
        kin, pot = arm.energy(q, dq)
        assert kin - pot == pytest.approx(lagrangian(arm, q, dq), rel=1e-9, abs=1e-9)


def test_dM_minus_2C_is_skew_symmetric():
    h = 1e-6
    for _ in range(50):
        arm, (q, dq, _) = random_arm(), random_state()
        a = arm.mass_matrix((q[0] + h * dq[0], q[1] + h * dq[1]))
        b = arm.mass_matrix((q[0] - h * dq[0], q[1] - h * dq[1]))
        d11, d12, d22 = ((x - y) / (2 * h) for x, y in zip(a, b))
        (c11, c12), (c21, c22) = arm.coriolis_matrix(q, dq)
        assert (d11 - 2 * c11, d22 - 2 * c22) == pytest.approx((0, 0), abs=1e-6)
        assert (d12 - 2 * c12) + (d12 - 2 * c21) == pytest.approx(0, abs=1e-6)


def swing(arm, q, dq, dt, T):
    for _ in range(round(T / dt)):
        q, dq = arm.step(q, dq, (0.0, 0.0), dt)
    return q, dq


def test_free_swing_conserves_energy():
    q, dq = (0.3, 0.8), (0.0, 0.0)
    e0 = sum(FREE.energy(q, dq))
    e1 = sum(FREE.energy(*swing(FREE, q, dq, 0.001, 5.0)))
    assert abs(e1 - e0) < 1e-6 * 20                         # the swing exchanges about 20 J


def test_friction_only_takes_energy_out():
    q, dq, last = (0.3, 0.8), (0.0, 0.0), math.inf
    for _ in range(3000):
        e = sum(ARM.energy(q, dq))
        assert e <= last + 1e-9
        last = e
        q, dq = ARM.step(q, dq, (0.0, 0.0), 0.001)


def test_integrator_is_fourth_order():
    """Halving the step divides the error by 16."""
    end = lambda dt: [v for part in swing(FREE, (-1.2, 0.8), (0.0, 0.0), dt, 0.4) for v in part]
    ref = end(0.0002)
    err = [math.dist(end(dt), ref) for dt in (0.008, 0.004, 0.002)]
    assert 15 < err[0] / err[1] < 18 and 15 < err[1] / err[2] < 18


def test_small_swings_have_the_frequencies_of_the_linearised_arm():
    """Around the hanging arm M q'' + K q = 0. Start in one mode shape: it must come back
    after exactly one period."""
    m11, m12, m22 = FREE.mass_matrix((-math.pi / 2, 0.0))
    k22 = FREE.g * FREE.m2 * FREE.c2
    k11 = FREE.g * (FREE.m1 * FREE.c1 + FREE.m2 * FREE.l1) + k22
    a, b, c = m11 * m22 - m12 ** 2, -(m11 * k22 + m22 * k11 - 2 * m12 * k22), k11 * k22 - k22 ** 2
    for sign in (1, -1):
        w2 = (-b + sign * math.sqrt(b * b - 4 * a * c)) / (2 * a)
        shape = (-(k22 - w2 * m12), k11 - w2 * m11)
        s = 1e-3 / math.hypot(*shape)
        q0 = (-math.pi / 2 + s * shape[0], s * shape[1])
        n = 2000
        q, dq = q0, (0.0, 0.0)
        for _ in range(n):
            q, dq = FREE.step(q, dq, (0.0, 0.0), 2 * math.pi / math.sqrt(w2) / n)
        assert q == pytest.approx(q0, abs=1e-8)


# --- motions ------------------------------------------------------------------------

def test_min_jerk_boundary_values_and_peak_speed():
    T = 0.8
    assert min_jerk(0, T) == (0, 0, 0) and min_jerk(T, T) == (1, 0, 0) and min_jerk(9, T)[0] == 1
    assert min_jerk(T / 2, T) == pytest.approx((0.5, 1.875 / T, 0))
    assert max(abs(min_jerk(T * k / 5000, T)[2]) for k in range(5001)) == pytest.approx(10 / math.sqrt(3) / T ** 2, rel=1e-6)


def line():
    return LineMove(ARM, (0.25, -0.30), (0.50, 0.25), 0.6)


@pytest.mark.parametrize("make", [line, lambda: JointMove((0.2, -1.0), (1.4, 0.5), 0.6)])
def test_speeds_and_accelerations_are_the_derivatives_of_the_position(make):
    move, h = make(), 1e-5
    for k in range(1, 60):
        t = 0.01 * k
        a, m, b = move.at(t - h), move.at(t), move.at(t + h)
        for i in (0, 1):
            assert m[1][i] == pytest.approx((b[0][i] - a[0][i]) / (2 * h), abs=1e-5)
            assert m[2][i] == pytest.approx((b[1][i] - a[1][i]) / (2 * h), abs=1e-3)


def test_line_move_keeps_the_tip_on_the_line():
    move = line()
    for k in range(61):
        x, y = ARM.tip(move.at(0.01 * k)[0])
        assert (x - 0.25) * 0.55 - (y + 0.30) * 0.25 == pytest.approx(0, abs=1e-12)


def test_line_across_the_back_does_not_jump_by_a_full_turn():
    move = LineMove(ARM, (-0.4, 0.2), (-0.4, -0.2), 1.0)          # atan2 jumps here
    q = [move.at(0.01 * k)[0][0] for k in range(101)]
    assert max(abs(b - a) for a, b in zip(q, q[1:])) < 0.05


def test_lines_outside_the_workspace_are_refused():
    for p0, p1 in (((0.4, 0.4), (0.4, -0.7)), ((-0.4, 0.05), (0.4, 0.05)), ((0.5, 0.5), (0.3, 0.3))):
        with pytest.raises(ValueError, match="workspace"):
            LineMove(ARM, p0, p1, 1.0)
    assert segment_range((-1, 1), (1, 1)) == pytest.approx((1, math.sqrt(2)))


def test_fastest_move_uses_exactly_the_torque_it_may():
    make = lambda T: LineMove(ARM, (0.25, -0.30), (0.50, 0.25), T)
    for use in (0.7, 1.0):
        T = fastest(ARM, make, use)
        p = peak_torque(ARM, make(T))
        assert max(p[0] / ARM.tau1, p[1] / ARM.tau2) == pytest.approx(use, rel=1e-6)
    assert fastest(ARM, make, 0.7) > fastest(ARM, make, 1.0)
    with pytest.raises(ValueError, match="hold"):
        fastest(replace(ARM, payload=30.0), make)


# --- controllers --------------------------------------------------------------------

STILL = JointMove((0.4, -0.9), (0.4, -0.9), 0.01)
G = Gains.bandwidth(15.0)
PLAIN = Arm(payload=0.7)


def hold(kind, model=PLAIN, seconds=6.0):
    return simulate(PLAIN, Controller(kind, model, G), STILL, hold=seconds)


def test_pd_sags_by_the_gravity_torque_over_the_stiffness():
    run = hold("pd")
    c = Controller("pd", PLAIN, G)
    q = run.q[-1]
    sag = [run.ref[-1][i] - q[i] for i in (0, 1)]
    assert sag == pytest.approx([PLAIN.gravity(q)[i] / (c.scale[i] * G.p) for i in (0, 1)], rel=1e-6)


def test_integral_and_gravity_terms_remove_the_sag():
    assert hold("pd").final_error > 0.02
    assert hold("pid").final_error < 1e-6
    assert hold("pd+gravity").final_error < 1e-12
    wrong = Arm(payload=0.0)
    assert hold("computed-torque", wrong).final_error > 0.01
    assert hold("computed-torque+i", wrong).final_error < 1e-6


def test_computed_torque_error_decays_like_a_critically_damped_spring():
    """With the right model e'' + 2we' + w^2 e = 0, so e = e0 (1 + wt) exp(-wt) for both joints."""
    q0 = (0.4 - 0.05, -0.9 + 0.08)
    run = simulate(PLAIN, Controller("computed-torque", PLAIN, G), STILL, hold=0.6, rate=20000, q0=q0)
    for t, q in list(zip(run.t, run.q))[::400]:
        decay = (1 + 15 * t) * math.exp(-15 * t)
        assert (0.4 - q[0], -0.9 - q[1]) == pytest.approx((0.05 * decay, -0.08 * decay), abs=1.5e-4)


def test_computed_torque_error_shrinks_with_the_control_period():
    e = [simulate(PLAIN, Controller("computed-torque", PLAIN, G), line(), rate=r).max_error for r in (500, 1000, 2000)]
    assert 1.8 < e[0] / e[1] < 2.2 and 1.8 < e[1] / e[2] < 2.2


def test_ranking_on_the_same_move():
    err = {k: simulate(PLAIN, Controller(k, PLAIN, G), line()).max_error for k in CONTROLLERS}
    assert err["computed-torque"] < 0.0005 < 0.01 < err["pid"] < err["pd"]


def test_torque_never_exceeds_the_limit_and_the_integral_does_not_wind_up():
    weak = replace(PLAIN, tau1=26.0, tau2=9.0)
    far = JointMove((-1.2, 0.3), (0.9, -0.9), 0.25)                 # much too fast for these drives
    run = simulate(weak, Controller("pid", weak, G), far, hold=4.0)
    assert run.saturated > 0.03
    assert max(abs(t[0]) for t in run.tau) <= 26.0 and max(abs(t[1]) for t in run.tau) <= 9.0
    assert run.final_error < 1e-3
    assert max(q[0] for q in run.q) < 0.9 + 0.6                     # a wound-up integral overshoots far more


def test_a_slow_control_loop_never_comes_to_rest():
    """The model is exact, but at 40 torque updates a second a 60 rad/s loop shakes between the limits."""
    fast, slow = (simulate(PLAIN, Controller("computed-torque", PLAIN, Gains.bandwidth(60.0)), line(), rate=r, hold=3.0)
                  for r in (1000, 40))
    assert fast.final_error < 1e-9 and fast.saturated == 0
    assert max(slow.error[-20:]) > 0.005 and slow.saturated > 0.5


def test_settling_time():
    run = simulate(PLAIN, Controller("pid", PLAIN, G), line(), hold=3.0)
    s = run.settling_time(0.001)
    k = next(i for i, t in enumerate(run.t) if t >= run.move_time + s - 1e-9)
    assert run.error[k - 1] > 0.001 and all(e <= 0.001 for e in run.error[k:])
    assert simulate(PLAIN, Controller("pd", PLAIN, G), line()).settling_time(0.001) is None


def test_bad_input_is_refused():
    for bad in (dict(l1=0), dict(payload=-1), dict(tau2=0)):
        with pytest.raises(ValueError):
            Arm(**bad)
    with pytest.raises(ValueError):
        Controller("magic", PLAIN, G)
    with pytest.raises(ValueError):
        Gains.bandwidth(0)
    with pytest.raises(ValueError):
        simulate(PLAIN, Controller("pd", PLAIN, G), line(), rate=0)
