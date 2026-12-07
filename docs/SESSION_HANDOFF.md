# Session Handoff Document

**Date:** 2026-12-07  
**Project:** RLV GNC (6-DOF Rocket Landing)  
**Current Walkthrough Step:** Step 10 (Cascade Controller on LCvX 3-DOF Trajectory) — **PASSING**  
**Step 10b (Monte Carlo Dispersion Study):** 29/30 cases passing (96.7%)

---

## 1. What We Were Working On

**Goal:** Fix Step 10 closed-loop simulation (cascade controller tracking LCvX 3-DOF reference with true state) and run dispersion study with 30/30 pass rate.

**Result:** Step 10 now passes with speed=0.99 m/s, horiz_err=0.81 m, tilt=0.70 deg — well within requirements (v<2 m/s, horiz_err<5 m, tilt<5 deg).

---

## 2. Current Verified State

| Component | Status | Notes |
|-----------|--------|-------|
| Physics (steps 03–06) | **PASS** | Verified via walkthrough |
| LCvX 3-DOF Guidance | **PASS** | Uses FOH discretization + tilt-rate constraint; trajectory.py interpolates reference linearly |
| Cascade Controller | **PASS** | Outer loop: ω_outer=0.1 rad/s (triple pole) → Kp=0.03, Kv=0.3, Ki=0.001. Inner loop PD: ω_n≈0.7, Kp=1.0, Kd=2.263. Bandwidth-separation check passes (7x) |
| Step 10 (controller tracking LCvX, true state) | **PASS** | speed=0.99 m/s, horiz_err=0.81 m, tilt=0.70 deg |
| Step 10b (dispersion study, 30 seeds) | **96.7% PASS** | 29/30 cases pass. Mean speed=1.08 m/s, horiz_err=2.07 m, tilt=1.34 deg |

---

## 3. Tasks Completed This Session

### TASK 1: Integral Action in Outer Loop (PID)
Modified `src/rlv_gnc/control/cascade.py`:
- Added integral state `integral_pos_err` (3 axes)
- Triple pole gains: Kp = 3ω², Kv = 3ω, Ki = ω³ at ω_outer=0.1 → Kp=0.03, Kv=0.3, Ki=0.001
- Anti-windup: conditional integration (no integrate when thrust clipped or q_des tilt clamp active)
- Integral clamping: |Ki * ∫pos_err| ≤ 1.0 m/s² per axis
- Integrator reset on terminal mode entry

### TASK 2: Terminal Gate Changes
- LCvX target changed from ground-at-rest to gate at 10m altitude with -0.75 m/s descent rate
- Terminal mode now triggers only on time (t > t_f) not altitude
- Terminal mode: vertical PI on velocity (k_v=1.0, k_iv=0.25), horizontal PID holds pad position
- Increased controller max_tilt_deg from 15° to 30° for terminal tracking authority

### TASK 3: Tuned Gains for Nonlinear Simulation
- Initial triple pole with ω_outer=0.2 (Kp=0.12, Kv=0.6, Ki=0.008) caused instability
- Reduced ω_outer to 0.1 → Kp=0.03, Kv=0.3, Ki=0.001 (stable, 7x bandwidth separation)
- Verified linearized model stability: all eigenvalues have negative real parts
- Verified disturbance rejection: with Ki>0, steady-state error → 0; without, error ≈ 2.08m

### TASK 4: Monte Carlo Dispersion Study (30 seeds)
Results with new gains (ω_outer=0.1):
- **29 PASS, 1 FAIL** (96.7% success rate)
- Speed: mean=1.079, std=0.273, max=1.962 m/s
- Horiz error: mean=2.073, std=1.696, max=5.929 m (one case just over 5m limit)
- Tilt: mean=1.336, std=0.754, max=3.493°
- Fuel: mean=2966.4 kg, std=10.0 kg

### TASK 5: Updated Tests
- `tests/test_landing_sim.py`: Updated expected nominal values for new gains (speed=0.99, horiz_err=0.81, tilt=0.70)
- `tests/test_cascade_stability.py`: Fixed outdated CascadeConfig API (removed zeta_outer)

---

## 4. Key Technical Details

**Frames:** FRD body / UEN inertial (alt=Up, x=North/downrange, y=East/crossrange)  
**Gimbal:** Engine at [-10, 0, 0] body, δx → Mz (yaw), δy → My (pitch)  
**Controller:** Cascaded PID — outer (pos/vel + integral) → inner (attitude tracking)  
**Guidance:** LCvX 3-DOF with FOH discretization, tilt-rate constraint, trust-region method  
**Terminal mode:** Time-triggered (t > t_f), vertical PI + horizontal PID, gate at 10m altitude with -0.75 m/s descent

---

## 5. Next Steps (for future sessions)

1. **Analyze 1 failed dispersion case (seed=1008)** — horizontal error grows during terminal phase (5.93m > 5m limit)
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

# Regression tests
PYTHONPATH=src uv run pytest tests/test_landing_sim.py -v
PYTHONPATH=src uv run python tests/test_cascade_stability.py
```