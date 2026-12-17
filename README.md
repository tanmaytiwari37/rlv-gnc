# RLV 6-DOF GNC Simulator

Portfolio-quality Guidance, Navigation & Control simulator for reusable launch vehicle vertical landing.

## Overview

This project implements a full 6-DOF closed-loop landing simulation with:
- **Guidance**: Lossless Convexification (LCvX) fuel-optimal 3-DOF trajectory optimization
- **Navigation**: 15-state Multiplicative Extended Kalman Filter (MEKF) fusing IMU, GNSS, and radar altimeter
- **Control**: Cascaded position/attitude controller with thrust-vector gimbal

The simulator runs at multiple rates: plant/IMU 500 Hz, control 50 Hz, GNSS 5 Hz, radar 20 Hz.

## Demo

### Interactive Single-Run Viewer (Plotly HTML)

```bash
# Run one landing and open interactive HTML in browser
uv run python scripts/demo.py --seed 0

# Run without opening browser (for CI/headless)
uv run python scripts/demo.py --seed 0 --no-open

# Try a different seed or navigation mode
uv run python scripts/demo.py --seed 95 --nav mekf --no-open
```

Output: `runs/demo_seed<N>.html` with 3D trajectory, time-series panels, and animated rocket.

### RLV Landing Lab (Streamlit Web App)

```bash
# Start the web app
uv run streamlit run app.py
```

Then open http://localhost:8501 in your browser. Three tabs:
- **Single Landing**: Monte Carlo seed or custom parameters (wind, thrust error, offsets, failure injections)
- **Monte Carlo**: Load latest MC results, see pass rate, touchdown scatter, failed seeds table
- **About**: Plain-English explanation of guidance, navigation, control, and pass criteria

## Results

| Metric | Value |
|--------|-------|
| Monte Carlo Pass Rate (v2, 100 runs) | 92% |
| Nominal landing speed | ~1.2 m/s |
| Nominal horizontal error | ~0.5 m |
| Nominal max tilt | ~3° |

*Detailed results pending Monte Carlo analysis.*

## How it works

### Guidance
- LCvX (Lossless Convexification) solves a 3-DOF fuel-optimal problem as a Second-Order Cone Program (SOCP)
- 100 nodes, 42 s time horizon, trust-region method with CLARABEL solver
- Glide-slope constraint, max tilt 30°, max angular rate 10°/s

### Navigation
- 15-state MEKF: position (3), velocity (3), attitude (3), accel bias (3), gyro bias (3)
- Error-state formulation with Hamilton quaternion (scalar-first)
- IMU at 500 Hz (predict), GNSS pos/vel at 5 Hz, radar altitude at 20 Hz (update)

### Control
- Outer loop: PD + integral on position/velocity error → tilt command
- Inner loop: PD on attitude rate error → gimbal commands (pitch/yaw)
- Throttle: PD on vertical speed with feed-forward from reference thrust
- Cascade gains: ω_outer = 0.1 rad/s, ω_inner = 0.7 rad/s, ζ_inner = 0.8

## How to run

```bash
# Install dependencies
uv sync

# Run full test suite
MPLBACKEND=Agg uv run pytest -q

# Nominal landing (truth navigation)
MPLBACKEND=Agg uv run python walkthrough/step_10_controller_on_lcvx.py

# MEKF offline consistency (NEES)
MPLBACKEND=Agg uv run python walkthrough/step_11_mekf.py

# Failure cases (GNSS outage, thrust drop)
MPLBACKEND=Agg uv run python walkthrough/step_13_failures.py

# Monte Carlo (runs in background, ~8 min for 100 runs)
MPLBACKEND=Agg uv run python scripts/run_mc.py --num-runs 100

# Reproduce all verification steps
MPLBACKEND=Agg uv run python scripts/reproduce_all.py
```

## Project Structure

```
rlv-gnc/
├── src/rlv_gnc/
│   ├── core/           # Config, integrator, quaternion math
│   ├── dynamics/       # 6-DOF rigid body, atmosphere, actuators
│   ├── guidance/       # LCvX 3-DOF, trajectory representation
│   ├── control/        # Cascade controller
│   ├── navigation/     # MEKF15, sensors
│   ├── simulation/     # Unified landing simulation
│   └── viz/            # Plotly landing viewer
├── scripts/
│   ├── demo.py         # Single-run HTML viewer
│   ├── run_mc.py       # Monte Carlo runner
│   └── reproduce_all.py # Verification script
├── walkthrough/        # Step-by-step notebooks/scripts
├── tests/              # Unit and integration tests
├── runs/               # Monte Carlo outputs (git-ignored)
├── app.py              # Streamlit web app
├── pyproject.toml
└── CLAUDE.md           # Project rules
```

## Verification

- **Test suite**: 112 tests pass (unit: dynamics, quaternion, MEKF, guidance, control, integration)
- **Step 10**: Nominal landing with truth navigation → PASS
- **Step 11**: MEKF offline NEES consistency → 95% of time steps within 3-sigma
- **Step 13**: Failure cases (GNSS outage 20-35s, thrust drop 10% at 15s) → expected degraded performance

## Known Limits & Future Work

- LCvX solved only at startup (no re-planning); terminal phase uses pure hover feed-forward
- MEKF linearization assumptions may degrade at high tilt angles
- No aerodynamic forces beyond drag (no lift, no plume-surface interaction)
- Wind modeled as steady vertical profile; no turbulence
- Monte Carlo pass rate 92% — throttle margin analysis ongoing (see T3)
- No formal verification of gain margins or robustness bounds