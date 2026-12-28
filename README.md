<h1 align="center">RLV Vertical Landing — 6-DOF GNC Simulator</h1>

<p align="center">
  <b>Autonomous powered-descent Guidance, Navigation and Control for a reusable rocket booster, written from scratch in Python.</b>
</p>

<p align="center">
  <a href="https://github.com/tanmaytiwari37/rlv-gnc/actions/workflows/ci.yml"><img src="https://github.com/tanmaytiwari37/rlv-gnc/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12">
  <img src="https://img.shields.io/badge/solver-CVXPY%20%2B%20Clarabel-6f42c1" alt="CVXPY + Clarabel">
  <img src="https://img.shields.io/badge/plant-Numba%20RK4%20500%20Hz-orange" alt="Numba RK4">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

A 20-tonne booster starts **1 km above the pad**, falling at **~50 m/s** and **~300 m off to the side**. It must touch down
upright on a 5 m pad at **under 2 m/s**, using only noisy sensors, with wind, engine and mass uncertainties.
The simulator plans a fuel-optimal path, estimates its own state from an IMU, GNSS and a radar altimeter, and steers the
engine to land.

<p align="center"><img src="docs/figures/demo.gif" width="900" alt="Animated landing, seed 0"></p>

---

## Contents
[Results](#results) · [Architecture](#architecture) · [Mathematical model](#mathematical-model) ·
[Guidance](#guidance--lossless-convexification-lcvx) · [Navigation](#navigation--15-state-multiplicative-ekf) ·
[Control](#control--cascaded-loops) · [Verification](#verification) · [Debugging log](#debugging-log) ·
[Known limits](#known-limits--future-work) · [Run it](#run-it)

---

## Results

| | Result | Requirement |
|---|---|---|
| **Nominal landing** | **0.76 m/s**, 0.15 m from centre, 0.71° tilt (true state); 0.91 m/s, 0.84 m, 0.57° with MEKF navigation | < 2 m/s, < 5 m, < 5° |
| **Monte Carlo**, 100 runs, MEKF + physical dispersions | **100 / 100** pass (95 % CI: 96.3 – 100 %) · worst case 1.44 m/s, 3.27 m, 1.85° | — |
| **Filter consistency**, offline, 10 runs | NEES **14.25** (15 expected, χ² band 11.80 – 18.58) | inside band |
| **Filter consistency**, 100 dispersed closed-loop runs | mean NEES **9.00** (9 expected: position, velocity, attitude) | ≈ dof |
| **GNSS outage** 20 – 35 s (IMU + radar only) | **PASS**: nav error grows to 9.4 m (3σ bound 16.5 m), recovers when GNSS returns | land |
| **Unmodelled thrust loss** −10 % at t = 15 s | **PASS**: 1.74 m/s (8.9 m/s before the vertical-channel redesign) | land |
| **Tests** | 98 passed, 1 skipped (planned SCvx) · CI on every push | 0 failed |

Full Monte Carlo summary: [docs/results_summary.md](docs/results_summary.md).

### Monte Carlo statistics

Default configuration: single guidance solve, no in-flight replanning, MEKF navigation, all dispersions on.

| Metric | Mean | 95th pct | Max | Limit |
|---|---:|---:|---:|---:|
| Touchdown speed [m/s] | 0.88 | 1.03 | 1.44 | 2 |
| Horizontal error [m] | 1.52 | 2.58 | 3.27 | 5 |
| Tilt at touchdown [deg] | 0.81 | 1.51 | 1.85 | 5 |
| Max gimbal deflection [deg] | 2.75 | 3.61 | 4.50 | 15 |
| Fuel used (flown) [kg] | 3823 | 3919 | 3929 | — |
| Mean NEES (pos, vel, att) [-] | 9.00 | 12.06 | 13.63 | 9 expected |

The 95 % interval on the success rate is the Wilson interval for k = 100 successes in M = 100 runs
(rule of three: failure rate ≤ 3 % at 95 % confidence):

```math
p \in \frac{\hat p + \frac{z^2}{2M} \pm z\sqrt{\frac{\hat p(1-\hat p)}{M} + \frac{z^2}{4M^2}}}{1 + \frac{z^2}{M}}
= [\,0.963,\ 1.000\,], \qquad \hat p = 1.00,\ z = 1.96
```

<p align="center">
  <img src="docs/figures/mc_touchdown.png" width="48%" alt="Monte Carlo touchdown scatter">
  <img src="docs/figures/mc_nees.png" width="48%" alt="NEES per run">
</p>
<p align="center"><img src="docs/figures/mc_histograms.png" width="97%" alt="Touchdown histograms"></p>

<p align="center"><img src="docs/figures/demo_seed0.png" width="70%" alt="Seed 0: nominal landing"></p>
<p align="center"><img src="docs/figures/before_roll_fix/demo_seed95.png" width="48%" alt="Seed 95 before the roll fix: FAIL">
<img src="docs/figures/demo_seed95.png" width="48%" alt="Seed 95 after the roll fix: PASS"></p>
<p align="center"><i>Seed 95, the largest initial roll rate. Left: before the roll fix, the tilt command climbs to the
30° clamp after the gate (17 m/s at touchdown). Right: with the tilt-only attitude it lands at 0.96 m/s, 1.33 m, 0.16°.</i></p>

### The roll bug: from 92/100 to 100/100

The first full Monte Carlo landed **92/100**. The 8 failures looked unrelated until the dispersion draws were
compared: **every failed seed was among the 13 largest initial roll rates**, and none of the 82 seeds below 0.6°/s failed.

| Initial roll rate (absolute) | Seeds | Failed before fix | Failed after fix |
|---|---:|---:|---:|
| > 0.8 °/s | 10 | 7 | 0 |
| 0.6 – 0.8 °/s | 8 | 1 | 0 |
| < 0.6 °/s | 82 | 0 | 0 |

A single gimballed engine produces **no roll torque**, so an initial roll rate never decays (seed 95: +1.73°/s, about
92° of roll by touchdown). The controller built its desired attitude with **zero roll**, so its attitude error
contained the growing roll angle and the pitch/yaw corrections went into body axes that had rolled away; at 90° pitch
and yaw are swapped. The fix controls only what the engine can control, the **tilt**, and keeps the current roll
(see [Control](#control--cascaded-loops)). Before/after figures: `docs/figures/before_roll_fix/`.

### Design experiments

Replanning and free final time were measured **before** the roll fix; their trade-offs should be re-evaluated with it.

| Experiment | Outcome | Decision |
|---|---|---|
| **Tilt-only desired attitude** (keep current roll, re-point body x only) | Monte Carlo **92/100 → 100/100**; all 8 former failures pass with large margins | **adopted (default)** |
| **Replanning every 2 s** from the MEKF estimate (LCvx re-solve, integrator reset) | 92/100, different failures; max gimbal doubles (mean 6.3°, 95th pct 13.4°) because the reference jumps at each replan | rejected |
| **Smooth replanning every 4 s** (first node = current thrust, no integrator reset) | gimbal spikes removed (worst 10°, others ≤ 7°); 5/12 of the hardest seeds pass vs 4/12; below the ≥ 95/100 adoption rule | option, off by default |
| **Free final time** (golden-section search on t_f ∈ [30, 60] s) | fuel falls monotonically with t_f: **−672 kg (−22.7 %)** at 30 s vs 42 s, but the more aggressive burn loses a landing (seeds 0 – 9: 8/10 → 7/10) | t_f = 42 s kept: **fuel vs robustness trade-off** |
| **Throttle-margin hypothesis** for the failures | throttle never clips and the reference never nears T_min / T_max | rejected (the cause was roll) |

---

## Architecture

```mermaid
flowchart LR
    subgraph G["Guidance (LCvx, solved once)"]
        LC["Fuel-optimal 3-DOF SOCP<br/>CVXPY + Clarabel<br/>glide slope, tilt, thrust bounds"]
    end
    subgraph N["Navigation (MEKF)"]
        EKF["15 error states<br/>δr δv δθ δb_a δb_g<br/>Joseph update, NEES"]
    end
    subgraph C["Control (cascade, 50 Hz)"]
        OL["Outer PID<br/>horizontal ω=0.1, vertical ω=1.0"] --> IL["Inner attitude PD<br/>gain-scheduled ω_n=0.7, ζ=0.8"]
    end
    subgraph P["6-DOF plant (500 Hz)"]
        PL["Rigid body + variable mass<br/>drag, wind, TVC lag & limits<br/>RK4 / Numba"]
    end
    LC -- "r_ref, v_ref, a_ref" --> OL
    EKF -- "r̂, v̂, q̂, ω̂" --> OL
    IL -- "throttle, gimbal" --> PL
    PL -- "IMU 500 Hz · GNSS 5 Hz · radar 20 Hz" --> EKF
```

**6-DOF everywhere it matters.** The plant, the navigation filter and the controller are full 6-DOF (translation and
rotation). Only the trajectory *planner* uses a 3-DOF point-mass model, which is standard practice for convex
powered-descent guidance; a 6-DOF planner (SCvx) is listed under future work.

| Block | Rate | Method |
|---|---|---|
| Plant | 500 Hz | 14-state rigid body, RK4, Numba-compiled |
| IMU / GNSS / radar | 500 / 5 / 20 Hz | white noise + bias random walk; radar measures slant range |
| Navigation | 500 Hz predict | multiplicative EKF, 15 error states |
| Control | 50 Hz | cascaded PID (translation) + scheduled PD (attitude), terminal mode below 10 m |
| Guidance | once (replanning optional) | lossless convexification, SOCP |

---

## Mathematical model

### Frames and state
Inertial frame **I**: flat, non-rotating, origin at the pad, axes **Up–East–North** (x up). Body frame **B**: x along the
nose, engine gimbal point at $`\mathbf r_T = [-\ell_T, 0, 0]^\top`$ with $`\ell_T = 10`$ m.
Attitude is the unit quaternion $`q = q_{\mathcal I \leftarrow \mathcal B}`$ (Hamilton, scalar first).

```math
\mathbf x = \begin{bmatrix} \mathbf r^\top & \mathbf v^\top & q^\top & \boldsymbol\omega^\top & m \end{bmatrix}^\top \in \mathbb R^{14},
\qquad
C_{\mathcal I\mathcal B}(q) = (q_0^2 - \mathbf q_v^\top \mathbf q_v)\, I_3 + 2\,\mathbf q_v \mathbf q_v^\top + 2 q_0 [\mathbf q_v^{\times}]
```

### Translational dynamics and mass flow
```math
\dot{\mathbf r} = \mathbf v, \qquad
\dot{\mathbf v} = \frac{1}{m}\, C_{\mathcal I\mathcal B}(q)\,\big(\mathbf T_{\mathcal B} + \mathbf F_{\text{aero},\mathcal B}\big) + \mathbf g,
\qquad \dot m = -\frac{\|\mathbf T_{\mathcal B}\|}{I_{sp}\, g_0},
\qquad \mathbf g = [-g_0, 0, 0]^\top
```
Drag acts on the air-relative velocity $`\mathbf v - \mathbf w`$ (mean wind plus turbulence) with an exponential atmosphere
$`\rho(h) = \rho_0 e^{-h/H}`$.

### Rotational kinematics and dynamics
```math
\dot q = \tfrac12\, q \otimes \begin{bmatrix} 0 \\ \boldsymbol\omega \end{bmatrix},
\qquad
J\dot{\boldsymbol\omega} = \mathbf r_T \times \mathbf T_{\mathcal B} + \mathbf M_{\text{aero}} - \boldsymbol\omega \times J\boldsymbol\omega
```
The quaternion is renormalised after every step. Inertia is interpolated between wet and dry values as propellant burns.

### Thrust-vector control
Small-angle gimbal deflections $`\delta_1, \delta_2`$ (limit ±15°) give the body thrust and the control torque:
```math
\mathbf T_{\mathcal B} = T\begin{bmatrix} 1 \\ \delta_1 \\ \delta_2 \end{bmatrix},
\qquad
\mathbf r_T \times \mathbf T_{\mathcal B} = \begin{bmatrix} 0 \\ +\ell_T T \delta_2 \\ -\ell_T T \delta_1 \end{bmatrix}
```
A single gimballed engine gives no roll torque. Each actuator is a rate-limited first-order lag (gimbal τ = 50 ms,
20°/s; throttle τ = 100 ms), throttle mapped as $`T = T_{\min} + \eta\,(T_{\max} - T_{\min})`$:
```math
\dot\delta = \operatorname{sat}_{\pm\dot\delta_{\max}}\!\left(\frac{\delta_{\text{cmd}} - \delta}{\tau}\right), \qquad |\delta| \le \delta_{\max}
```

### Vehicle and sensor parameters

| Vehicle | Value | Sensors | Value |
|---|---|---|---|
| Wet / dry mass | 20 000 / 5 000 kg | IMU rate | 500 Hz |
| Specific impulse | 282 s | Accel noise density / bias RW | 0.01 m/s²/√Hz · 1e-4 m/s²/√s |
| Thrust range | 150 kN – 1 MN | Gyro noise density / bias RW | 0.001 rad/s/√Hz · 1e-5 rad/s/√s |
| Gimbal limit / rate / lag | ±15° · 20°/s · 50 ms | GNSS (5 Hz) | σ = 2 m, 0.1 m/s |
| Engine arm ℓ_T | 10 m | Radar altimeter (20 Hz) | σ = 0.5 m slant range |

**Monte Carlo dispersions (1σ):** initial position 10 m, velocity 1 m/s, attitude 1°, plus mass, body rate,
air density ±10 %, wind 2 m/s, thrust ±2 %, Isp ±1 %, inertia ±5 %, and independent sensor noise per run.

---

## Guidance — lossless convexification (LCvx)

The fuel-optimal landing is non-convex only because of the minimum-thrust bound. A slack variable $`\Gamma \ge \|\mathbf T\|`$
and the change of variables $`\mathbf u = \mathbf T/m,\ \sigma = \Gamma/m,\ z = \ln m`$ turn it into a second-order cone
program whose optimum is also optimal for the original problem (Açıkmeşe & Ploen, 2007):

```math
\begin{aligned}
\min_{\mathbf u_k,\ \sigma_k}\quad & -z_N \\
\text{s.t.}\quad & \ddot{\mathbf r} = \mathbf u + \mathbf g, \qquad \dot z = -\alpha\,\sigma, \qquad \alpha = \frac{1}{I_{sp}\,g_0} \\
& \|\mathbf u_k\| \le \sigma_k, \qquad \mathbf e_1^\top \mathbf u_k \ge \sigma_k \cos\theta_{\max} \quad (\theta_{\max} = 30^\circ) \\
& \mu_1\!\left[1 - (z - z_0) + \tfrac12 (z - z_0)^2\right] \le \sigma \le \mu_2\left[1 - (z - z_0)\right],
\qquad \mu_i = \rho_i\, e^{-z_0(t)} \\
& \left\| \begin{bmatrix} r_2 \\ r_3 \end{bmatrix} \right\| \tan\gamma_{gs} \le r_1 \quad (\gamma_{gs} = 70^\circ),
\qquad \|\mathbf u_{k+1} - \mathbf u_k\| \le \Delta u_{\max} \\
& \mathbf r_N = [10, 0, 0]^\top\ \text{m}, \qquad \mathbf v_N = [-0.75, 0, 0]^\top\ \text{m/s} \quad (\text{terminal gate})
\end{aligned}
```

Discretised with a **first-order hold** on $`\mathbf u`$ (exact for the double integrator with linearly interpolated input):
```math
\mathbf r_{k+1} = \mathbf r_k + \Delta t\,\mathbf v_k + \Delta t^2\!\left(\tfrac13\mathbf u_k + \tfrac16\mathbf u_{k+1}\right) + \tfrac12\Delta t^2\,\mathbf g,
\qquad
\mathbf v_{k+1} = \mathbf v_k + \tfrac{\Delta t}{2}\left(\mathbf u_k + \mathbf u_{k+1}\right) + \Delta t\,\mathbf g
```
Thrust is recovered as $`\mathbf T_k = \mathbf u_k e^{z_k}`$. After the gate (t > t_f) the reference holds the gate state with
a pure-hover feed-forward and the controller switches to its terminal mode.

---

## Navigation — 15-state multiplicative EKF

The IMU drives the nominal state; the filter estimates small errors and is corrected by GNSS and the radar altimeter.
Attitude uses a 3-parameter error, so the quaternion norm is never violated:
```math
q = \hat q \otimes \delta q(\delta\boldsymbol\theta),
\qquad
\delta\mathbf x = \begin{bmatrix} \delta\mathbf r^\top & \delta\mathbf v^\top & \delta\boldsymbol\theta^\top & \delta\mathbf b_a^\top & \delta\mathbf b_g^\top \end{bmatrix}^\top \in \mathbb R^{15}
```

**Sensor models:**
```math
\tilde{\mathbf a} = C_{\mathcal B\mathcal I}\big(\dot{\mathbf v} - \mathbf g\big) + \mathbf b_a + \mathbf n_a,
\qquad
\tilde{\boldsymbol\omega} = \boldsymbol\omega + \mathbf b_g + \mathbf n_g,
\qquad
\tilde\rho = \frac{h}{\cos\theta_{\text{tilt}}} + n_\rho,\quad h = \mathbf e_1^\top \mathbf r
```

**Error dynamics** $`\delta\dot{\mathbf x} = F\,\delta\mathbf x + G\,\mathbf n`$:
```math
\delta\dot{\mathbf v} = -\hat C[\hat{\mathbf a}^{\times}]\,\delta\boldsymbol\theta - \hat C\,\delta\mathbf b_a - \hat C\,\mathbf n_a,
\qquad
\delta\dot{\boldsymbol\theta} = -[\hat{\boldsymbol\omega}^{\times}]\,\delta\boldsymbol\theta - \delta\mathbf b_g - \mathbf n_g
```
```math
F = \begin{bmatrix}
0 & I_3 & 0 & 0 & 0 \\
0 & 0 & -\hat C[\hat{\mathbf a}^{\times}] & -\hat C & 0 \\
0 & 0 & -[\hat{\boldsymbol\omega}^{\times}] & 0 & -I_3 \\
0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0
\end{bmatrix},
\qquad
G = \begin{bmatrix}
0 & 0 & 0 & 0 \\
-\hat C & 0 & 0 & 0 \\
0 & -I_3 & 0 & 0 \\
0 & 0 & I_3 & 0 \\
0 & 0 & 0 & I_3
\end{bmatrix}
```

**Prediction** (each IMU step, $`\Delta t = 2`$ ms) and **measurement Jacobians**:
```math
\Phi = I + F\Delta t + \tfrac12 F^2 \Delta t^2, \qquad Q_d = G\,Q_c\,G^\top \Delta t, \qquad P^- = \Phi P \Phi^\top + Q_d
```
```math
H_r = [\,I_3\ \ 0\ \ 0\ \ 0\ \ 0\,], \qquad
H_v = [\,0\ \ I_3\ \ 0\ \ 0\ \ 0\,], \qquad
H_\rho = \left[\,\tfrac{1}{\hat c}\mathbf e_1^\top\ \ \ 0\ \ \ \tfrac{\hat h}{\hat c^{2}}\,\mathbf e_1^\top \hat C[\mathbf e_1^{\times}]\ \ \ 0\ \ \ 0\,\right]
```

**Joseph-form update, injection and reset:**
```math
K = P^- H^\top \big(H P^- H^\top + R\big)^{-1}, \qquad
P^+ = (I - KH)\,P^-(I - KH)^\top + K R K^\top, \qquad
\hat q \leftarrow \frac{\hat q \otimes [\,1,\ \tfrac12\delta\hat{\boldsymbol\theta}\,]}{\|\cdot\|}
```

**Consistency test (NEES):** for a consistent filter $`\epsilon_k`$ is χ²-distributed with n degrees of freedom; the
M-run average must stay inside the two-sided band:
```math
\epsilon_k = \mathbf e_k^\top P_k^{-1} \mathbf e_k, \qquad
\frac{\chi^2_{Mn}(0.025)}{M} \le \bar\epsilon_k \le \frac{\chi^2_{Mn}(0.975)}{M}
```

---

## Control — cascaded loops

**Outer loop (translation).** With $`\mathbf e = \mathbf r_{\text{ref}} - \hat{\mathbf r}`$, a PID on each axis plus the guidance
feed-forward gives the commanded acceleration. Placing a triple pole at $`-\omega`$ fixes all three gains:
```math
\mathbf a_{\text{cmd}} = \mathbf a_{\text{ref}} + K_p\,\mathbf e + K_v\,\dot{\mathbf e} + K_i \!\int\! \mathbf e\,dt,
\qquad
(s+\omega)^3 = s^3 + 3\omega s^2 + 3\omega^2 s + \omega^3
\ \Rightarrow\ K_v = 3\omega,\ K_p = 3\omega^2,\ K_i = \omega^3
```

| Channel | ω [rad/s] | Why | Integrator clamp |
|---|---:|---|---:|
| Horizontal (via tilt) | 0.1 | must stay ≥ 7× slower than the attitude loop it commands | 1 m/s² |
| Vertical (via throttle) | 1.0 | no attitude loop in the path; bound 1/(10 τ_throttle) | 3 m/s² |

Anti-windup by conditional integration (frozen while an actuator saturates). The thrust command follows from
$`\mathbf f = \mathbf a_{\text{cmd}} - \mathbf g`$: magnitude $`T = m\,\|\mathbf f\|`$, desired nose direction
$`\mathbf f/\|\mathbf f\|`$ with a 30° tilt clamp.

**Inner loop (attitude).** The attitude error $`\delta\boldsymbol\theta`$ aligns body x with the desired thrust direction. The
loop is gain-scheduled on the control effectiveness $`a = \ell_T T / J`$, so its bandwidth stays constant as thrust
and mass change:
```math
\ddot{\theta} = a\,\delta \ \Rightarrow\
\delta_{\text{cmd}} = K_p\,\delta\theta - K_d\,\omega, \qquad
K_p = \frac{\omega_n^2}{a}, \quad K_d = \frac{2\zeta\omega_n}{a}, \qquad \omega_n = 0.7\ \text{rad/s},\ \zeta = 0.8
```

**Stability check.** Linearised closed loop (outer PID + inner PD + gimbal lag), slowest eigenvalue real part versus
the horizontal bandwidth. This analysis set ω = 0.1:

| ω_outer [rad/s] | 0.10 | 0.15 | 0.20 | 0.25 |
|---|---:|---:|---:|---:|
| max Re(λ) | −0.069 | −0.068 | −0.002 | **+0.052** (unstable) |

**Tilt-only desired attitude.** A single gimballed engine cannot produce roll torque, so the desired attitude must not
ask for a roll. It keeps the vehicle's current roll and rotates the nose onto the desired thrust direction
$`\mathbf d_{\mathcal I}`$ by the smallest possible rotation:
```math
\mathbf d_{\mathcal B} = C_{\mathcal I\mathcal B}(\hat q)^\top \mathbf d_{\mathcal I}, \qquad
q_{\text{des}} = \hat q \otimes q_{\min}(\mathbf e_1 \to \mathbf d_{\mathcal B})
\;\Rightarrow\;
\delta\boldsymbol\theta = 2\,\mathrm{vec}\big(\hat q^{*} \otimes q_{\text{des}}\big) = [\,0,\ \theta_y,\ \theta_z\,]^\top
```
The axis of $`q_{\min}`$ is perpendicular to $`\mathbf e_1`$, so the roll error is zero by construction and the
pitch/yaw errors are measured about the actual body axes for any roll angle.

**Terminal mode** (below the 10 m gate): vertical-velocity PI to $`v_{td} = -0.75`$ m/s ($`k_v = 1.0,\ k_{iv} = 0.25`$),
horizontal position hold over the pad; contact at h ≤ 0.

---

## Verification

Every number in this README comes from a script in the repository.

| Check | Result |
|---|---|
| Physics: free fall, hover, rocket equation, energy / momentum conservation | analytic values reproduced |
| Numba plant vs reference Python plant | identical |
| Strapdown: perfect IMU data integrated for 20 s | 0.032 m / 0.004 m/s / 0.002° |
| MEKF Jacobian F vs central finite differences | 0.05 % max relative error |
| MEKF with perfect sensors | 2.8 mm max position error |
| MEKF NEES, 10 runs | 14.25 inside [11.80, 18.58]; block ratios 0.89 – 1.17 |
| Truth-log self-consistency | a vs dv/dt RMS 5.7e-4 m/s²; ω vs dq/dt RMS 7e-9 rad/s |
| Tilt-only attitude | roll error < 1e-12 rad for 1000 random attitudes; error size independent of roll; seed 95 lands |
| Closed loop | nominal, GNSS outage and thrust-loss regression tests |
| Demo / app reproduce the Monte Carlo exactly | same worker function, regression-tested |
| CI | ruff + fast test suite on every push |

---

## Debugging log

The project kept a record of every significant bug with its root cause and the evidence for the fix (23 entries).
A selection:

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 3 | Vehicle tumbled "even at low gains" | outer loop (1.78 rad/s) faster than the attitude loop it commands (0.7 rad/s) | bandwidth-separated gains, eigenvalue check |
| 6 | LCvx path tracking drifted | extra factor ½ in the first-order-hold position update | corrected discretisation |
| 8 | Attitude ~25× slower than designed | gimbal rate limit applied to the command before the actuator lag | rate limit on the actuator state |
| 10 | 0/30 dispersed landings | dispersion script simulated differently from the nominal run | one shared `simulate_landing()` |
| 12 | MEKF NEES ≈ 1.9 × 10⁶ | inconsistent initialisation; radar modelled as altitude, not slant range | P₀-consistent start, slant range |
| 13 | MEKF overconfident (NEES 60) | a **2 ms** measurement-timing offset: tiny but *systematic* | timing fix → 14.25 / 15 |
| 14 | Strapdown test "passed" with 14.8 m error | tolerances loosened until green; 100 Hz IMU | strict tolerances; 500 Hz IMU |
| 16 | Filter attitude turned at half the gyro rate | rotation angle halved twice; a test re-implemented the same formula | fixed; tests call production code |
| 17 | 30° tilt after the end of the guidance path | reference extrapolated past t_f; terminal-mode windup | hold final node, anti-windup |
| 19 | 10 % thrust loss → 8.9 m/s crash | vertical axis used the slow horizontal gains (~40 m sag) | separate fast vertical channel |
| 20 | Fixes "verified" but Monte Carlo unchanged | the check ran a different code path | one worker for Monte Carlo, diagnostics and demo |
| 22 | Replanning doubled gimbal demand | reference jump + integrator reset at every replan | first node = current thrust, no reset |
| 23 | 8/100 Monte Carlo failures, seed 95 at the 30° tilt clamp | desired attitude built with zero roll; uncontrollable roll from the initial roll rate corrupted the pitch/yaw errors | tilt-only desired attitude → **100/100** |

**Recurring lessons:** small *systematic* errors and duplicated code paths caused far more trouble than noise or tuning,
and the last failures were found by correlating them with the random draws, not by tuning the controller.

---

## Known limits & future work

- **Roll is uncontrolled.** The tilt-only attitude makes the controller immune to roll, but the vehicle still spins at its
  initial roll rate. A real booster would add RCS thrusters or grid fins for roll; that is the natural next actuator.
- 100 runs bound the failure rate to ≤ 3 % (95 % confidence). A 500-run Monte Carlo would tighten that to ≤ 0.6 %.
- Guidance is solved **once** with a fixed flight time (42 s); replanning and free final time exist as options (see
  *Design experiments*).
- Horizontal bandwidth ω = 0.15 rad/s has the same linear margin as 0.10 but collapsed under dispersions; that test
  predates the roll fix and should be repeated.
- The vertical-channel bandwidth sits exactly on its design bound (1/10 of the throttle time constant).
- **Stretch goal:** 6-DOF successive convexification (SCvx) guidance.

---

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

| Command | What it does |
|---|---|
| `uv sync` | install everything |
| `MPLBACKEND=Agg uv run pytest -q` | full test suite |
| `uv run python scripts/demo.py --seed 0` | one landing → interactive 3-D page in the browser |
| `uv run python scripts/demo.py --seed 95` | the hardest case (largest initial roll rate; failed before the roll fix) |
| `uv run streamlit run app.py` | **RLV Landing Lab**: sliders, failure cases, Monte Carlo map |
| `MPLBACKEND=Agg uv run python scripts/run_mc.py --num-runs 100` | Monte Carlo (~8 min on 5 cores); `--replan-period 4.0` for replanning |
| `MPLBACKEND=Agg uv run python scripts/make_figures.py` | figures in `docs/figures` + summary table |
| `MPLBACKEND=Agg uv run python scripts/reproduce_all.py` | everything except the Monte Carlo, one PASS/FAIL table |

**RLV Landing Lab** (`app.py`): pick any Monte Carlo seed, or set wind, thrust error and starting offset with sliders,
switch GNSS outage or thrust loss on, press *Run*, and watch the 3-D animation with the PASS/FAIL verdict and time
histories of altitude, speed, tilt, throttle, gimbal and navigation error with its 3σ bound.

### Project structure
```
src/rlv_gnc/
  core/         config, quaternion maths, RK4 integrator
  dynamics/     6-DOF rigid body, atmosphere, actuators
  guidance/     LCvx 3-DOF solver, reference trajectory, replanner
  navigation/   sensor models, 15-state MEKF
  control/      cascaded controller
  simulation/   simulate_landing(): the one closed-loop simulation used everywhere
  viz/          interactive Plotly landing viewer
scripts/        run_mc.py, demo.py, make_figures.py, reproduce_all.py
app.py          RLV Landing Lab (Streamlit)
walkthrough/    step-by-step scripts that build the simulator up from free fall to the full loop
tests/          unit, regression and closed-loop tests
docs/           derivations, figures, results, development notes
```

---

## References

1. B. Açıkmeşe, S. R. Ploen, "Convex Programming Approach to Powered Descent Guidance for Mars Landing", *Journal of Guidance, Control, and Dynamics*, 2007.
2. L. Blackmore, B. Açıkmeşe, D. P. Scharf, "Minimum-Landing-Error Powered-Descent Guidance for Mars Landing Using Convex Optimization", *JGCD*, 2010.
3. F. L. Markley, "Attitude Error Representations for Kalman Filtering", *JGCD*, 2003.
4. J. Solà, "Quaternion kinematics for the error-state Kalman filter", arXiv:1711.02508, 2017.
5. Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001 (NEES consistency tests).

Developed with AI coding assistants for code generation and review; design decisions, verification and the debugging
record are documented in this repository.

## License

MIT, see [`LICENSE`](LICENSE).
