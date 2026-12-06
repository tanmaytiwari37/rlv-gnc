# Session Handoff Document

**Date:** 2026-12-06  
**Project:** RLV GNC (6-DOF Rocket Landing)  
**Current Walkthrough Step:** Step 10 (Cascade Controller on LCvX 3-DOF Trajectory) — **PASSING**  
**Step 10b (Monte Carlo Dispersion Study):** 23/30 cases passing (76.7%)

---

## 1. What We Were Working On

**Goal:** Fix Step 10 closed-loop simulation (cascade controller tracking LCvX 3-DOF reference with true state) and run dispersion study.

**Result:** Step 10 now passes with speed=0.91 m/s, horiz_err=0.54 m, tilt=0.98 deg — well within requirements (v<2 m/s, horiz_err<5 m, tilt<5 deg).

---

## 2. Current Verified State

| Component | Status | Notes |
|-----------|--------|-------|
| Physics (steps 03–06) | **PASS** | Verified via walkthrough |
| LCvX 3-DOF Guidance | **PASS** | Uses FOH discretization + tilt-rate constraint; trajectory.py interpolates reference linearly |
| Cascade Controller | **PASS** | Outer loop: ω_outer=0.2 rad/s, ζ=0.8 → Kp=0.04, Kv=0.32. Inner loop PD: ω_n≈0.707, Kp=1.0, Kd=2.263. Bandwidth-separation check passes |
| Step 10 (controller tracking LCvX, true state) | **PASS** | speed=0.91 m/s, horiz_err=0.54 m, tilt=0.98 deg |
| Step 10b (dispersion study, 30 seeds) | **76.7% PASS** | 23/30 cases pass. Mean speed=1.395 m/s, horiz_err=1.218 m, tilt=1.492 deg |

---

## 3. Tasks Completed This Session

### TASK 1: Unified Simulation Function
Created `src/rlv_gnc/simulation/landing_sim.py` with single function `simulate_landing(cfg, x0=None, seed=None, log_detail=False, dispersions=None, atmosphere_dispersions=None, vehicle_dispersions=None) -> SimulationResult` containing all Step 10 logic:
- LCvX 3-DOF solve (FOH discretization, tilt-rate constraint)
- Trajectory.from_lcvx_solution() for reference interpolation
- CascadeController (outer ω=0.2, inner ω=0.707, ζ=0.8 both)
- ActuatorModel (gimbal at [-10,0,0] body, δx→Mz, δy→My)
- Multi-rate: 500 Hz plant, 50 Hz control, 1 Hz logging
- rk4_step_6dof with contact detection
- Terminal descent mode below 5m altitude

Both `step_10_controller_on_lcvx.py` and `step_10b_dispersions.py` now call this unified function.

### TASK 2: Regression Test
Created `tests/test_landing_sim.py` with three tests:
- `test_landing_sim_nominal`: Verifies speed=0.91±0.05, horiz_err=0.54±0.05, tilt=0.98±0.05 (all pass)
- `test_landing_sim_with_seed`: Reproducibility with same seed
- `test_landing_sim_failed_lcvx`: Graceful failure handling

All tests pass with `PYTHONPATH=src uv run pytest tests/test_landing_sim.py -v`.

### TASK 3: Dispersion Study (30 seeds)
Rewrote `walkthrough/step_10b_dispersions.py` to use `ProcessPoolExecutor(max_workers=5)` with `run_single_monte_carlo()`:
- Dispersions: pos ±20m (1σ=10m), vel ±2 m/s (1σ=1 m/s), mass ±2% (1σ=50kg), att ±1° (1σ=1°), rate ±0.5°/s (1σ=0.5°/s)
- Also: atmosphere (density ±10%, wind ±2 m/s), vehicle (thrust ±2%, Isp ±1%, inertia ±5%)
- Prints per-case table and summary statistics
- Failed cases show tail 25 lines of 1 Hz log + LCvX status/t_f

**Results (30 cases):**
- **23 PASS, 7 FAIL** (76.7% success rate)
- Speed: mean=1.395, std=0.877, max=3.27 m/s
- Horiz error: mean=1.218, std=0.747, max=2.75 m
- Tilt: mean=1.492, std=1.152, max=4.29°
- Failures show LCvX status/t_f and last 25 log lines for diagnosis

### TASK 4: Updated This Document
- Removed incorrect "sign/axis mismatch" claim (the old bug was in step_10b's separate simulation logic, not the unified function)
- Added verified Step 10 results and dispersion study statistics

---

## 4. Key Technical Details

**Frames:** FRD body / UEN inertial (alt=Up, x=North/downrange, y=East/crossrange)  
**Gimbal:** Engine at [-10, 0, 0] body, δx → Mz (yaw), δy → My (pitch)  
**Controller:** Cascaded PD — outer (pos/vel) → inner (attitude tracking)  
**Guidance:** LCvX 3-DOF with FOH discretization, tilt-rate constraint, trust-region method  
**Terminal mode:** Below 5m altitude, zero horizontal velocity target  

---

## 5. Next Steps (for future sessions)

1. **Analyze 7 failed dispersion cases** — check if LCvX feasibility or controller saturation
2. **Step 11: MEKF state estimation** — add sensor noise and estimator
3. **Step 12: SCvX 6-DOF guidance** — replace LCvX 3-DOF with full 6-DOF convex solver
4. **Fix stale tests** — 6 tests need API updates (13→14 states, renamed methods)
5. **Fix test_cascade_signs.py** — replace `return bool` with `assert`

---

## 6. How to Run

```bash
# Step 10 nominal
PYTHONPATH=src uv run python walkthrough/step_10_controller_on_lcvx.py

# Step 10b dispersion study (30 cases, parallel)
PYTHONPATH=src uv run python walkthrough/step_10b_dispersions.py

# Regression test
PYTHONPATH=src uv run pytest tests/test_landing_sim.py -v
```