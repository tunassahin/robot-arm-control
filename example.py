"""Pick-and-place: how well does each controller follow the same move, and what happens
when the gripper holds something the controller doesn't know about?"""

from dataclasses import replace

from armlab import CONTROLLERS, Arm, Controller, Gains, JointMove, LineMove, fastest, peak_torque, simulate

EMPTY = Arm()
LOADED = replace(EMPTY, payload=1.5)
A, B = (0.25, -0.30), (0.50, 0.25)
W = 15.0                                    # rad/s


def main():
    make = lambda T: LineMove(LOADED, A, B, T)
    t0 = fastest(LOADED, make, use=0.8)
    p = peak_torque(LOADED, make(t0))
    print(f"Straight line {A} -> {B} m with 1.5 kg: fastest at 80 % torque {t0:.3f} s "
          f"(peaks {p[0]:.1f} and {p[1]:.1f} N·m)")
    T = 0.6
    print(f"\nMove in {T} s, controllers at 1 kHz, bandwidth {W:g} rad/s\n")
    print(f"{'controller':18s}{'payload':>12s}{'max error':>12s}{'at rest':>10s}{'settles to 1 mm':>18s}")
    for kind in CONTROLLERS:
        for model, label in ((LOADED, "known"), (EMPTY, "not known")):
            run = simulate(LOADED, Controller(kind, model, Gains.bandwidth(W)), LineMove(LOADED, A, B, T), hold=1.5)
            s = run.settling_time()
            print(f"{kind:18s}{label:>12s}{1e3 * run.max_error:9.2f} mm{1e3 * run.final_error:7.2f} mm"
                  f"{'never' if s is None else f'{s:.2f} s':>18s}")
    q0, q1 = EMPTY.inverse(*A), EMPTY.inverse(*B)
    mid = EMPTY.tip(JointMove(q0, q1, T).at(T / 2)[0])
    print(f"\nMoving the joints instead of the tip: halfway, the tip is at ({mid[0]:.3f}, {mid[1]:.3f}) m, "
          f"not on the straight line.")


if __name__ == "__main__":
    main()
