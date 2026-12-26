# RLV Vertical Landing — 6-DOF GNC Simulator

Autonomous powered-descent **Guidance, Navigation and Control** for a reusable rocket booster, written from scratch in Python.
A 20-tonne vehicle starts ~1 km above the pad, falling at ~50 m/s and ~300 m off to the side, and must touch down upright
on a 5 m pad at under 2 m/s — using only noisy sensors, with wind, engine and mass uncertainties.

![CI](https://github.com/<your-username>/rlv-gnc/actions/workflows/ci.yml/badge.svg)

<!-- Replace with your recording: docs/figures/demo.gif (Win + Alt + R while the demo plays) -->
![Demo](docs/figures/demo.gif)

---

## Results at a glance

| | Result |
|---|---|
| Nominal landing (MEKF navigation) | **0.76 m/s**, 0.15 m from pad centre, 0.71° tilt |
| Monte Carlo, 100 runs, MEKF + physical dispersions | **92 / 100 pass** (limits: < 2 m/s, < 5 m, < 5°) |
| Navigation filter consistency (MEKF, 15 states) | NEES **14.25** vs 15 expected (10 runs); **9.0** vs 9 over 100 dispersed runs |
| GNSS outage 20–35 s (IMU + radar only) | **PASS** — position error grows to 9.5 m, recovers after GNSS returns |
| Unmodelled thrust loss −10 % at t = 15 s | **PASS** — 1.74 m/s (was 8.9 m/s before the vertical-channel redesign) |
| Test suite | 94 passed, 1 skipped, 0 failed; CI on every push |

<!-- After `python scripts/make_figures.py`, paste its printed table here -->
### Monte Carlo statistics

**92/100 landings passed (92 %).** Failed seeds: 1, 6, 48, 55, 66, 93, 95, 96 (see *Known limits*).

| Metric | Mean | 95th pct | Max | Limit |
|---|---|---|---|---|
| Touchdown speed [m/s] | 1.27 | 2.51 | 17.07 | 2 |
| Horizontal error [m] | 2.26 | 4.91 | 34.40 | 5 |
| Tilt [deg] | 1.73 | 4.17 | 30.70 | 5 |
| Max gimbal [deg] | 2.92 | 4.07 | 11.60 | 15 |
| Mean NEES (pos, vel, att) [-] | 9.00 | 12.01 | 13.64 | 9 expected |

![Monte Carlo touchdown](docs/figures/mc_touchdown.png)
![Touchdown statistics](docs/figures/mc_histograms.png)
![Filter consistency](docs/figures/mc_nees.png)

---

## How it works

```
            ┌──────────── Guidance (LCvx) ────────────┐
            │ fuel-optimal 3-DOF path, solved once     │
            │ convex SOCP (CVXPY + Clarabel)           │
            └──────────────┬───────────────────────────┘
                           │ reference r(t), v(t), thrust(t)
 sensors ──► Navigation ───┼──► Control (cascade) ──► throttle + engine gimbal ──► 6-DOF plant
 IMU 500 Hz  (MEKF, 15     │    outer: position/velocity PID                       rigid body, variable mass,
 GNSS 5 Hz    error states)│    inner: attitude PD (gain-scheduled)                drag, wind, actuator lag
 radar 20 Hz               │    terminal mode below 10 m                           RK4 @ 500 Hz (Numba)
```

**Plant.** 14-state rigid body (position, velocity, quaternion, body rates, mass) in a flat-Earth Up-East-North frame,
variable mass and inertia, rocket equation, atmospheric drag and wind, thrust-vector control with a ±15° gimbal
(20°/s rate limit, first-order lag) and a throttleable engine (150 kN – 1 MN). RK4 at 500 Hz, compiled with Numba.

**Guidance — lossless convexification (LCvx).** The non-convex minimum-thrust constraint is relaxed with a slack variable
so the fuel-optimal landing becomes a second-order cone program that is solved to global optimality. First-order-hold
discretisation, glide-slope cone, tilt limit 30°, terminal gate at 10 m altitude descending at 0.75 m/s.

**Navigation — multiplicative EKF.** 15-state error-state filter (position, velocity, attitude, accelerometer bias,
gyro bias). The quaternion is propagated with the gyro; the filter estimates a 3-parameter attitude error, so the
quaternion constraint is never violated. Updates from GNSS position/velocity and a radar altimeter measuring slant range
along the body axis. Joseph-form covariance update, consistency checked with NEES.

**Control — cascaded loops.**
- *Horizontal outer loop:* PID with a triple pole at ω = 0.1 rad/s, kept ≥ 7× slower than the attitude loop it commands.
- *Vertical outer loop:* PID at ω = 1.0 rad/s acting directly through the throttle (no attitude loop in the path,
  so it can be 10× faster) — this is what makes the vehicle reject a 10 % thrust loss.
- *Inner attitude loop:* PD with gains scheduled on thrust and inertia (ω_n = 0.7 rad/s, ζ = 0.8).
- Anti-windup by conditional integration; terminal descent mode below the 10 m gate.
- Gains derived from bandwidth requirements and verified with linear eigenvalue analysis, not hand-tuned.

Full derivations (dynamics, quaternion kinematics, LCvx, MEKF Jacobians): `docs/` and the Formulas & Derivations document.

---

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                                                     # install
MPLBACKEND=Agg uv run pytest -q                             # tests
uv run python scripts/demo.py --seed 0                      # one landing → interactive 3-D page in the browser
uv run python scripts/demo.py --seed 95                     # a failing case, to see what goes wrong
uv run streamlit run app.py                                 # "RLV Landing Lab": sliders, failure cases, Monte Carlo map
MPLBACKEND=Agg uv run python scripts/run_mc.py --num-runs 100   # Monte Carlo (~8 min on 5 cores)
MPLBACKEND=Agg uv run python scripts/make_figures.py        # figures in docs/figures + summary table
MPLBACKEND=Agg uv run python scripts/reproduce_all.py       # everything above except Monte Carlo, one PASS/FAIL table
```

**RLV Landing Lab** (`app.py`) — pick any Monte Carlo seed or set wind, thrust error and starting offset with sliders,
switch GNSS outage / thrust loss on, press *Run*, and watch the 3-D animation with the PASS/FAIL verdict, time histories
of altitude, speed, tilt, throttle, gimbal and navigation error (with its 3σ bound).

---

## Verification

Every number above comes from a script in this repository.

- **Physics:** free fall, hover, rocket equation and energy/momentum conservation tests; the Numba plant is checked
  against the reference Python implementation.
- **Strapdown:** integrating perfect IMU data reproduces the true trajectory to 0.03 m / 0.002° over 20 s.
- **Filter Jacobian:** analytic F matrix checked against finite differences (0.05 % max relative error).
- **Filter regression:** perfect sensors → 2.8 mm position error; NEES inside the χ² band over 10 seeds.
- **Closed loop:** nominal landing, dispersion study, GNSS outage and thrust-loss cases as regression tests.
- **CI:** ruff + the fast test suite on every push.

### Debugging log (selected)

The project kept a record of every significant bug, its root cause and the evidence for the fix. A few:

| Symptom | Root cause | Fix |
|---|---|---|
| Vehicle tumbled "even at low gains" | Outer loop (1.78 rad/s) faster than the attitude loop it commands (0.7 rad/s) | Bandwidth-separated gains; eigenvalue check |
| Attitude responded ~25× slower than designed | Gimbal rate limit applied to the command before the actuator lag | Rate limit on the actuator state |
| LCvx path tracking drifted | Extra factor ½ in the first-order-hold position update | Corrected discretisation |
| MEKF NEES ≈ 1.9 × 10⁶ | Filter started inconsistently with P₀; radar modelled as altitude instead of slant range | Consistent initialisation, slant-range model |
| MEKF overconfident (NEES 60) | A **2 ms** measurement-timing offset — a tiny but *systematic* error the filter absorbed into attitude and gyro bias | Timing fix → NEES 14.25 / 15 |
| Filter attitude turned at half the gyro rate | Rotation angle halved twice in the quaternion update | Corrected; tests now call production code instead of re-implementing formulas |
| Tests "passed" but proved nothing | Tests returned a bool instead of asserting; tolerances loosened until green | Strict assertions; never loosen a test to pass |
| Catastrophic tilt after the end of the guidance path | Reference extrapolated past its final time; integrator windup in terminal mode | Hold final node, hover feed-forward, anti-windup |
| 10 % thrust loss → 8.9 m/s crash | Vertical axis used the slow horizontal gains (~40 m sag per 1.2 m/s²) | Separate fast vertical channel |
| Fixes "verified" but Monte Carlo unchanged | The check ran a different code path than the Monte Carlo | One shared worker for Monte Carlo, diagnostics and the demo |

Lesson that recurs: **small systematic errors and duplicated code paths caused more trouble than noise or tuning.**

---

## Known limits & future work

Honest status at release:

- **8 of 100 Monte Carlo runs fail.** Seven are marginal (horizontal error 3–7 m together with 3–7° tilt at touchdown);
  one (seed 95) diverges during powered descent and reaches the 30° tilt clamp. Root cause still open: a throttle-margin
  hypothesis was tested and rejected (throttle never saturates), and the failed runs do not have larger dispersions than
  the passing ones. Next step: in-flight re-planning from the estimated state.
- Guidance is solved **once**, with a fixed flight time (42 s). Planned: free-final-time search and re-planning at ~1 Hz.
- Horizontal outer-loop gain ω = 0.15 rad/s has the same linear margin as 0.10 but collapses under dispersions —
  a nonlinear saturation effect not yet explained.
- The vertical channel bandwidth sits exactly at its design bound (1/10 of the throttle time constant).
- 6-DOF successive convexification (SCvx) guidance: planned stretch goal.

### Replanning experiment (T18/T19)

In-flight re-planning was tested with `--replan-period 4.0 s` over 100 Monte Carlo seeds (T18). Result: 93/100 pass (93.0%), max gimbal 95th pct 5.86 deg (≤8 deg ✓), but pass rate below the 95% threshold required to make it the default. Failed seeds: 6, 17, 55, 66, 93, 95, 96. The final default Monte Carlo (T19, replanning OFF) also gives 92/100 pass — essentially the same. **Decision: replanning stays OFF**; the `--replan-period` option remains available. Root cause of the remaining failures (seeds 1, 6, 48, 55, 66, 93, 95, 96) is attitude-control saturation (gimbal 15°, tilt 30° clamps) under large initial dispersions, not the guidance reference — see `docs/diag_seed95.md`.

---

## Project structure

```
src/rlv_gnc/
  core/         config, quaternion maths, RK4 integrator
  dynamics/     6-DOF rigid body, atmosphere, actuators
  guidance/     LCvx 3-DOF solver, reference trajectory
  navigation/   sensor models, 15-state MEKF
  control/      cascaded controller
  simulation/   simulate_landing() — the one closed-loop simulation used everywhere
  viz/          interactive Plotly landing viewer
scripts/        run_mc.py, demo.py, make_figures.py, reproduce_all.py
app.py          RLV Landing Lab (Streamlit)
walkthrough/    step-by-step scripts that build the simulator up from free fall to the full loop
tests/          unit, regression and closed-loop tests
docs/           derivations, figures, development notes
```

**Conventions:** inertial frame Up-East-North; body x along the nose; quaternion q_I←B (Hamilton, scalar-first); SI units.

---

## References

- B. Açıkmeşe, S. R. Ploen, "Convex Programming Approach to Powered Descent Guidance for Mars Landing", *JGCD*, 2007.
- L. Blackmore, B. Açıkmeşe, D. P. Scharf, "Minimum-Landing-Error Powered-Descent Guidance for Mars Landing Using Convex Optimization", *JGCD*, 2010.
- F. L. Markley, "Attitude Error Representations for Kalman Filtering", *JGCD*, 2003.
- J. Solà, "Quaternion kinematics for the error-state Kalman filter", 2017.

Developed with AI coding assistants for code generation and review; design decisions, verification and debugging
records are documented in this repository.

## License

MIT — see `LICENSE`.