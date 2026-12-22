"""The README figure: the tip's path and error with each controller, payload known and not known."""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from armlab import Controller, Gains, LineMove, simulate  # noqa: E402
from example import A, B, EMPTY, LOADED, W  # noqa: E402

STYLE = {"pid": ("#7d828b", "PID"), "pd+gravity": ("#2f6db5", "PD + gravity"), "computed-torque": ("#c2410c", "computed torque"),
         "computed-torque+i": ("#2e8540", "computed torque + integral")}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [0.92, 1, 1]})

runs = {(k, m): simulate(LOADED, Controller(k, model, Gains.bandwidth(W)), LineMove(LOADED, A, B, 0.6), hold=1.4)
        for k in STYLE for m, model in (("known", LOADED), ("unknown", EMPTY))}
a = ax[0]
r = runs["pid", "known"]
for k in range(0, 601, 75):
    q = r.q[k]
    (ex, ey), (x, y) = LOADED.elbow(q), LOADED.tip(q)
    a.plot([0, ex, x], [0, ey, y], color="#1b1d22", lw=5, alpha=0.10 + 0.5 * (k == 600), solid_capstyle="round")
a.plot([A[0], B[0]], [A[1], B[1]], "k--", lw=1.2, label="planned line")
for (k, m), run in runs.items():
    if k in ("pid", "computed-torque"):
        p = [LOADED.tip(q) for q in run.q]
        a.plot(*zip(*p), color=STYLE[k][0], ls="-" if m == "known" else ":", lw=1.8,
               label=f"{STYLE[k][1]}, payload {'known' if m == 'known' else 'not known'}")
a.plot(0, 0, "o", ms=9, mfc="white", mec="#1b1d22", mew=2)
a.set_aspect("equal"); a.set_xlim(-0.08, 0.62); a.set_ylim(-0.42, 0.76)
a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.set_title("Tip path, 1.5 kg in the gripper", fontsize=11, loc="left")
a.legend(fontsize=7.6, frameon=False, loc="upper left")
for i, m, title in ((1, "known", "The controller knows the payload"), (2, "unknown", "The controller thinks the gripper is empty")):
    for k, (c, name) in STYLE.items():
        run = runs[k, m]
        ax[i].semilogy(run.t, [max(1e3 * e, 1e-3) for e in run.error], color=c, lw=1.9, label=name)
    ax[i].axvline(0.6, color="#aaa", lw=1, ls="--")
    ax[i].set_ylim(1e-2, 300); ax[i].set_xlim(0, 2); ax[i].grid(alpha=0.25)
    ax[i].set_xlabel("time [s]"); ax[i].set_ylabel("tip error [mm]"); ax[i].set_title(title, fontsize=11, loc="left")
ax[1].legend(fontsize=8, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(ROOT / "docs" / "arm.png", dpi=100)
