# GNC Simulator Walkthrough Documentation

## Part A: What We Are Building (Simple Terms)

### The Rocket Landing Problem

Imagine you're trying to land a pencil on its eraser end, but:
- The pencil is 40 meters tall and weighs 20,000 kg
- It's falling from 1 km up at 50 m/s
- You can only steer by tilting the engine (gimbal) and throttling thrust
- You have noisy sensors (IMU, GPS, radar)
- Wind pushes you around
- You must land vertically at < 5 m/s within 10 m of target

### The 4 Blocks (with Everyday Analogy)

```
┌─────────────────────────────────────────────────────────────────────┐
│                        GNC LOOP (like a human pilot)                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   ┌──────────────┐     ┌──────────────┐     ┌──────────────┐      │
│   │  DYNAMICS    │────▶│  NAVIGATION  │────▶│  GUIDANCE    │      │
│   │  (The Rocket)│     │  (Eyes/Inner │     │  (Brain/Plan)│      │
│   │              │     │   Ear)       │     │              │      │
│   │  - Physics   │     │  - IMU       │     │  - Where to  │      │
│   │  - Engine    │     │  - GPS       │     │    go        │      │
│   │  - Wind      │     │  - Radar     │     │  - Trajectory│      │
│   └──────▲───────┘     └──────▲───────┘     └──────▲───────┘      │
│         │                   │                   │                  │
│         │    ┌──────────────┴──────────────┐    │                  │
│         │    │         CONTROL             │    │                  │
│         └───▶│      (Hands/Feet)           │────┘                  │
│              │                           │                        │
│              │  - Compares plan vs actual│                        │
│              │  - Computes corrections   │                        │
│              └───────────────────────────┘                        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

| Block | Role | Analogy | Rate |
|-------|------|---------|------|
| **Dynamics** | The actual rocket physics | The rocket itself | 500 Hz |
| **Navigation** | Estimates true state from noisy sensors | Eyes + inner ear | 100 Hz |
| **Guidance** | Plans optimal trajectory to landing | Brain planning path | 0.5 Hz |
| **Control** | Tracks guidance plan, rejects disturbances | Hands on controls | 50 Hz |

### Multi-Rate Loop Diagram

```
TIME ─────────────────────────────────────────────────────────────▶

Plant (500 Hz, dt=0.002s):  ████████████████████████████████...
Nav   (100 Hz, dt=0.01s):    ████      ████      ████      ████
Ctrl  (50 Hz, dt=0.02s):      ████████      ████████      ██████
Guid  (0.5 Hz, dt=2.0s):       ████████████████████████████████
```

Each block runs at its own rate. The scheduler coordinates them.

---

## Part B: Map of the Code

### Source Files Table

| File | Purpose | Main Functions | Inputs/Outputs | Test Step |
|------|---------|----------------|----------------|-----------|
| **core/config.py** | YAML config loading with dataclasses | `load_config()`, dataclasses | YAML → Config objects | 00, 02 |
| **core/quaternion.py** | Numba-accelerated quaternion math | `quat_mul()`, `quat_to_dcm()`, `quat_exp()`, `quat_log()` | Quaternions, DCMs | 01 |
| **core/integrator.py** | RK4 with quaternion renormalization | `rk4_step_6dof()`, `rk4_integrate()` | State, control, dt → next state | 03, 04, 05, 06 |
| **dynamics/rigid_body_6dof.py** | 6-DOF EOM with quaternion attitude | `rigid_body_ode()`, `make_initial_state()` | 13-state, control → 13-state derivative | 03, 04, 05, 06, 07 |
| **dynamics/atmosphere.py** | Exponential atmosphere + wind | `get_density()`, `get_wind()` | Altitude → density, wind vector | 03 |
| **dynamics/actuators.py** | Throttle & gimbal first-order dynamics | `step()`, `reset()` | Throttle/gimbal cmd → actual | 04 |
| **guidance/lcvx_3dof.py** | 3-DOF Lossless Convexification | `solve()`, `LCvX3DOF` class | Initial state → 3-DOF trajectory | 08 |
| **guidance/scvx_6dof.py** | 6-DOF Sequential Convex Programming | `solve()`, `get_discrete_AB()` | 13-state → 6-DOF trajectory | 09 |
| **guidance/trajectory.py** | Trajectory representation & interpolation | `Trajectory`, `TrajectoryPoint`, `interpolate()` | Time, arrays → trajectory object | 08, 09, 10 |
| **guidance/replanner.py** | Guidance replanner at 0.5 Hz | `replan()`, `get_reference()` | Time, nav state → new trajectory | 12 |
| **control/tv_lqr.py** | Time-Varying LQR with Riccati | `compute_control()`, `compute_gains()` | State, time, ref → control cmd | 07, 10 |
| **navigation/mekf.py** | Multiplicative EKF (18-state nominal, 17-state error) | `predict_imu()`, `update_gnss()`, `update_radar()` | IMU/GNSS/Radar → 13-state estimate | 11 |
| **simulation/scheduler.py** | Multi-rate closed-loop coordinator | `run()`, `MultiRateScheduler` | Configs → SimulationLog | 12, 13 |

### Key Data Structures

**13-State Vector** (used by dynamics, control, guidance):
```
[ r_x, r_y, r_z,     # Position in UEN frame (m)
  v_x, v_y, v_z,     # Velocity in UEN frame (m/s)
  q_w, q_x, q_y, q_z,# Quaternion I←B (scalar-first, Hamilton)
  ω_x, ω_y, ω_z ]    # Body angular velocity (rad/s)
```

**Control Input** (4 elements):
```
[ throttle_frac,     # 0.0 to 1.0 (fraction of max thrust)
  gimbal_x,          # Pitch gimbal (rad, about body +y)
  gimbal_y,          # Yaw gimbal (rad, about body +z)
  gimbal_z ]         # Roll gimbal (rad, about body +x)
```

**MEKF Error State** (17 elements for covariance):
```
[ δr_x, δr_y, δr_z,     # Position error (m)
  δv_x, δv_y, δv_z,     # Velocity error (m/s)
  δθ_x, δθ_y, δθ_z,     # Attitude error as MRP (rad)
  δb_ax, δb_ay, δb_az,  # Accel bias error (m/s²)
  δb_gx, δb_gy, δb_gz,  # Gyro bias error (rad/s)
  δm, δmdot ]           # Mass & mass flow error
```

---

## Part C: How to Run

### Prerequisites

```bash
# In Git Bash (MINGW64) on Windows
cd C:/Users/dell/OneDrive/Documents/Tanmay_Document/PROJECTS/Categorized_Projects/GNC_Project/rlv-gnc

# Install with uv (uses UV_PROJECT_ENVIRONMENT outside OneDrive)
uv sync
# Or: pip install -e .
```

### Run Individual Steps

```bash
# Step 0: Environment check
uv run python walkthrough/step_00_environment.py

# Step 1: Frame/quaternion conventions
uv run python walkthrough/step_01_conventions.py

# ... etc for steps 2-13
uv run python walkthrough/step_XX_name.py
```

Each script:
- Prints a banner with what/why/equation
- Runs isolated checks using real project modules
- Prints `PASS`/`FAIL`/`WARN` for each check with numbers
- On `FAIL`, lists specific file+function suspects
- Saves plots to `logs/step_XX_name.png`

### Run All Steps (Recommended)

```bash
# In Git Bash
bash walkthrough/run_all.sh
```

This:
1. Runs all 14 steps in order
2. Saves each output to `logs/step_XX.txt`
3. Prints a final summary table
4. Writes `logs/SUMMARY.txt`

### Reading Output

```
STEP 02: Vehicle Configuration Sanity
  What we are checking: Load vehicle.yaml, compute T/W, delta-v...
  Why it matters: Wrong mass/thrust/Isp makes guidance plan impossible...
  Key equation: T/W = T/(m*g); Δv = Isp*g0*ln(m0/m1)

  PASS  T/W wet > 1.0: computed=1.02, expected=True
  PASS  Delta-v margin > 0: computed=1250.3, expected=0.0 m/s
  WARN  Glide slope margin: -5.2 deg (initial condition outside cone)
  FAIL  Gimbal unit chain: computed=False, expected=True
  Most likely causes:
    1. rlv_gnc/dynamics/rigid_body_6dof.py: Gimbal sign error
    2. rlv_gnc/control/tv_lqr.py: Controller outputs deg not rad

  OVERALL: FAIL - Vehicle config issues detected
```

- **PASS**: Computed value matches expected within tolerance
- **FAIL**: Significant mismatch - check listed causes
- **WARN**: Not fatal but indicates potential issue
- **OVERALL**: Summary for the step

### Logs & Plots

```
logs/
├── step_00_environment.txt
├── step_00_environment.png
├── step_01_conventions.txt
├── step_01_conventions.png
├── ...
├── step_13_monte_carlo.txt
├── step_13_monte_carlo.png
└── SUMMARY.txt
```

---

## Part D: Glossary

| Term | Definition |
|------|------------|
| **6-DOF** | Six Degrees of Freedom: 3 translation + 3 rotation |
| **Quaternion** | 4D vector [w,x,y,z] representing rotation; avoids gimbal lock |
| **DCM** | Direction Cosine Matrix: 3×3 rotation matrix (body ↔ inertial) |
| **RK4** | Runge-Kutta 4th order: numerical integration method |
| **LCvx** | Lossless Convexification: convexifies non-convex thrust constraint |
| **SCvx** | Sequential Convex Programming: iteratively linearizes non-convex problem |
| **Trust Region** | Limits step size in SCvx: ‖δx‖²+‖δu‖² ≤ Δ² |
| **Virtual Control** | Relaxation variable w added to dynamics, heavily penalized |
| **FOH** | First-Order Hold: discretization assuming linear control between nodes |
| **TV-LQR** | Time-Varying LQR: optimal gain sequence from Riccati backward pass |
| **MEKF** | Multiplicative EKF: uses quaternion error δq = q_true ⊗ q_est⁻¹ |
| **NEES** | Normalized Estimation Error Squared: εᵀP⁻¹ε ~ χ²(n) |
| **Monte Carlo** | Statistical simulation with random samples |
| **Glide Slope** | Minimum altitude/downrange ratio (keep trajectory shallow) |
| **Gimbal** | Engine tilt mechanism (pitch/yaw/roll) |
| **Isp** | Specific Impulse: engine efficiency (s); higher = more Δv per kg |
| **T/W** | Thrust-to-Weight ratio: T/(m·g); must be >1 to hover |

---

## Part E: Recommended Reading Order (For Beginners)

### 1. Start Here - Core Foundations
```
src/rlv_gnc/core/config.py          # How configuration works
src/rlv_gnc/core/quaternion.py      # Quaternion math (read with pen & paper)
src/rlv_gnc/core/integrator.py      # RK4 integration
```

### 2. Dynamics - The Physics
```
src/rlv_gnc/dynamics/rigid_body_6dof.py  # Main EOM (most important file)
src/rlv_gnc/dynamics/atmosphere.py       # Simple density/wind model
src/rlv_gnc/dynamics/actuators.py        # Throttle/gimbal dynamics
```

### 3. Guidance - Trajectory Optimization
```
src/rlv_gnc/guidance/trajectory.py       # Data structure first
src/rlv_gnc/guidance/lcvx_3dof.py        # 3-DOF convex (simpler)
src/rlv_gnc/guidance/scvx_6dof.py        # 6-DOF SCvx (complex)
src/rlv_gnc/guidance/replanner.py        # Closed-loop replanning
```

### 4. Control - Tracking
```
src/rlv_gnc/control/tv_lqr.py            # TV-LQR (read Riccati section)
```

### 5. Navigation - State Estimation
```
src/rlv_gnc/navigation/mekf.py           # MEKF (most complex file)
```

### 6. Integration - The Loop
```
src/rlv_gnc/simulation/scheduler.py      # Multi-rate scheduler
scripts/run_nominal.py                   # Entry point
scripts/run_mc.py                        # Monte Carlo
```

### 7. Tests - Expected Behavior
```
tests/test_quaternion.py
tests/test_dynamics.py
tests/test_guidance.py
tests/test_control.py
tests/test_navigation.py
tests/test_integration.py
```

---

## Troubleshooting Common Issues

| Issue | Likely Cause | Fix |
|-------|--------------|-----|
| `ModuleNotFoundError: rlv_gnc` | Package not installed | `uv sync` or `pip install -e .` |
| Numba `TypingError` | Dataclass in JIT function | Remove `@njit` or extract fields |
| SCvx "infeasible" | Initial state violates constraints | Check Step 2 margins |
| MEKF covariance blowup | Process noise too large / dt wrong | Check `_compute_discrete_noise` |
| Controller unstable | Gimbal sign wrong / Q/R weights | Check Step 4 gimbal test |
| Import errors in multiprocessing | Missing `if __name__ == "__main__"` | Add guard in scripts |

---

## Next Steps After Walkthrough

1. **Fix failing steps** - Use the "Most likely causes" to locate bugs
2. **Tune guidance parameters** - If Steps 8-9 fail, adjust config
3. **Run full Monte Carlo** - `python scripts/run_mc.py --runs 100 --workers 4`
4. **Analyze results** - `python scripts/plot_results.py runs/mc_results.h5`