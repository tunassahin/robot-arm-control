# robot-arm-control — how much does a controller gain from knowing the physics?

![tests](https://github.com/tunassahin/robot-arm-control/actions/workflows/tests.yml/badge.svg)

A two-link robot arm **from scratch**: kinematics, rigid-body dynamics, planned motions and five controllers, from a plain PD loop on each joint to computed-torque control. The simulated controller runs at a fixed rate with limited torque, as on a real drive, and it can be given a **wrong model** of the arm, because in practice the payload is never exactly what the controller thinks.

No dependencies. Try it in the browser at [tunasahin.com/projects/robot-arm-control](https://tunasahin.com/projects/robot-arm-control/): tap a point, watch the arm go there, change the gains. The page runs a line-by-line JavaScript port of this library.

![tip path and tip error for each controller](docs/arm.png)

*The same 0.6 s straight-line move with 1.5 kg in the gripper. Middle: the controller knows the payload. Right: it thinks the gripper is empty.*

## The worked example

A 0.40 + 0.30 m arm (3 + 2 kg) in a vertical plane carries 1.5 kg along a straight line from (0.25, −0.30) to (0.50, 0.25) m in 0.6 s. Every controller runs at 1 kHz with the same nominal bandwidth, 15 rad/s. `python example.py`:

| Controller | Payload | Largest tip error | Error at rest | Within 1 mm |
|---|---|---|---|---|
| PD on each joint | known | 85 mm | 84 mm | never |
| PID on each joint | known | 47 mm | 0.06 mm | 0.91 s after the move |
| PD + gravity | known | 52 mm | 0.00 mm | 0.46 s |
| **computed torque** | **known** | **0.19 mm** | **0.00 mm** | **always** |
| PID on each joint | not known | 148 mm | 5.2 mm | not in 1.5 s |
| PD + gravity | not known | 125 mm | 102 mm | never |
| computed torque | not known | 95 mm | **84 mm** | never |
| **computed torque + integral** | not known | **72 mm** | 0.99 mm | 1.5 s |

**A model makes the tracking error 250 times smaller, as long as the model is right.** With 1.5 kg it doesn't know about, the same computed-torque controller stops 84 mm away from its target and stays there. An integral term removes the error at rest, but slowly: it can only correct what it has already seen. For fast moves, telling the controller what is in the gripper is worth more than any gain.

## What's inside

| Module | Contents |
|---|---|
| [`armlab/model.py`](armlab/model.py) | `Arm`: forward and inverse kinematics (both elbow configurations), Jacobian, mass matrix, Coriolis matrix, gravity, viscous and Coulomb friction, forward and inverse dynamics, energy, a Runge–Kutta step |
| [`armlab/motion.py`](armlab/motion.py) | Minimum-jerk time law, joint moves and straight-line tip moves with exact speeds and accelerations, workspace check, peak torque of a move, the **fastest feasible duration** for given torque limits |
| [`armlab/control.py`](armlab/control.py) | PD, PID with anti-windup, PD + gravity compensation, computed torque, computed torque + integral; a simulation with zero-order hold, torque limits and a separate model for the controller |
| [`example.py`](example.py) | The table above |

M(q) q̈ + C(q, q̇) q̇ + G(q) + friction = τ. Computed torque chooses τ = M(q)(q̈_d + K_d ė + K_p e) + C q̇ + G + friction, which cancels the arm's own dynamics and leaves ë + K_d ė + K_p e = 0.

## Verification (tests)

- The equations of motion match **Lagrange's equation differentiated numerically**, for 40 random arms and states. The Lagrangian in the test is written from the velocities of the bodies and doesn't use the mass matrix.
- Ṁ − 2C is skew-symmetric, the mass matrix is positive definite, forward and inverse dynamics undo each other.
- A free swing without friction keeps its energy (error below 2·10⁻⁵ J in 5 s, about 20 J exchanged); friction only takes energy out; halving the step divides the integration error by 16.
- Small swings around the hanging arm come back after exactly one period of the **linearised arm's two natural modes**.
- Inverse kinematics undoes forward kinematics on 300 random arms; the Jacobian matches finite differences; the planned speeds and accelerations are the derivatives of the planned position.
- A PD loop sags by gravity torque ÷ stiffness, to 10⁻⁶. With the right model, the computed-torque error decays as (1 + ωt)e^(−ωt), the closed form.
- The remaining 0.19 mm comes from the 1 ms control period: the error halves when the rate doubles. At 40 Hz a 60 rad/s loop never comes to rest.
- Torques never exceed the limits, and the integral does not wind up while a drive is saturated.

## Usage

```bash
pip install -r requirements.txt
python example.py
pytest                         # 28 tests, ~2 s
python docs/make_figures.py    # regenerate the figure
```

```python
from armlab import Arm, Controller, Gains, LineMove, fastest, simulate

arm = Arm(payload=1.5)
make = lambda T: LineMove(arm, (0.25, -0.30), (0.50, 0.25), T)
T = fastest(arm, make, use=0.8)                       # 0.447 s with 80 % of the torque
run = simulate(arm, Controller("computed-torque", arm, Gains.bandwidth(15)), make(T))
print(1000 * run.max_error, "mm")
```

## Limits

- Rigid links and ideal torque sources: no gearbox backlash or elasticity, no rotor inertia, no current loop. On an arm with high gear ratios the rotor inertia dominates and simple joint PID works much better than it does here.
- The controller reads exact angles and speeds. Real encoders are quantised and the speed has to be estimated, which limits the usable bandwidth.
- Two joints in one plane. The method carries over to six, the closed-form equations do not.
- This is a simulation; it has not been compared with a real arm.

MIT licence.
