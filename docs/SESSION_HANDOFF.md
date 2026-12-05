# Session Handoff Document

**Date:** 2026-12-05  
**Project:** RLV GNC (6-DOF Rocket Landing)  
**Current Walkthrough Step:** Step 10 (TV-LQR Controller on SCvX 6-DOF Trajectory) — **FAILING**

---

## 1. What We Were Working On

**Goal:** Fix Step 10 closed-loop simulation (TV-LQR tracking SCvX 6-DOF reference with true state) to achieve <10m downrange error, <5 m/s touchdown speed, <5° tilt.

**Exact Problem:** The TV-LQR controller causes gimbal saturation (30° limit hit) and attitude divergence. The vehicle tilts over (up to 89°) and crashes instead of landing.

**Root Cause:** Fundamental architecture mismatch:
- SCvX 6-DOF reference trajectory assumes **zero gimbal** (thrust along body +x axis, attitude carries thrust direction)
- True plant needs **gimbal deflection** to produce lateral acceleration
- Outer loop TV-LQR demands lateral acceleration correction → inner loop converts to gimbal → gimbal produces moments → disturbs attitude → attitude can't track reference fast enough (20°/s gimbal rate limit, 30° authority limit)
- Result: Attitude error grows, gimbal saturates, vehicle diverges

---

## 2. Bugs Fixed So Far

| File | Root Cause | Fix | Verification |
|------|-----------|-----|--------------|
| `src/rlv_gnc/dynamics/rigid_body_6dof.py` | `make_initial_state()` put downrange in y (East) instead of z (North) in UEN frame | Changed `r[1] = downrange` → `r[2] = downrange` | Step 10 now starts with correct initial downrange=50m in z |
| `src/rlv_gnc/guidance/scvx_6dof.py` | SCvX had unconstrained yaw oscillations (crossrange) | Added `constrain_crossrange_thrust=True` config option | SCvX reference now has near-zero yaw gimbal |
| `src/rlv_gnc/control/tv_lqr.py` | Gimbal axis mapping inverted: `gimbal_x`→pitch, `gimbal_y`→yaw | Fixed to: `gimbal_x` (index 0) → YAW (Mz), `gimbal_y` (index 1) → PITCH (My) | Step 04 hover test passes gimbal sign checks |
| `src/rlv_gnc/control/tv_lqr.py` | Inner loop feedback sign error | Corrected PD feedback signs per dynamics derivation | Step 04 gimbal torque sign tests pass |

---

## 3. Parameter/Gain Changes

| Parameter | Old → New | Reason |
|-----------|-----------|--------|
| `TVLQRConfig.Q_pos` | 10.0 → 0.1 | Reduce outer loop aggressiveness to prevent demanding fast attitude changes |
| `TVLQRConfig.Q_vel` | 5.0 → 0.05 | Same as above |
| `TVLQRConfig.terminal_cost_boost` | 10.0 → 1.0 | Avoid aggressive terminal gains |
| `TVLQRConfig.Kp_gimbal` | 5.0 → 20.0 | Match working debug_longer.py gains |
| `TVLQRConfig.Kd_gimbal` | 2.0 → 5.0 | Match working debug_longer.py gains |
| `TVLQR.max_accel_rate` | 0.1 → 1.0 m/s³ | Allow outer loop to respond faster (inner loop still rate-limits) |
| `vehicle.yaml: gimbal_rate_max_deg_s` | 20.0 → 60.0 | Test if rate limit was bottleneck (it wasn't; 30° authority is) |
| `SCvX6DOFConfig.max_iters` | 10 → 1 | Use 1 iteration like debug_longer.py for smoother reference |

---

## 4. What Did NOT Work (Do Not Repeat)

| Attempt | Result | Why It Failed |
|---------|--------|---------------|
| **q_ref tracking with PD feedback** (current code) | Gimbal saturates at 30°, downrange error 123m | Outer loop demands lateral accel → needs gimbal >30° to track q_ref |
| **Direct gimbal command from desired accel** (in current body frame) | Gimbal saturates at 30°, downrange error 184m | Same fundamental issue: demanded lateral accel > gimbal authority |
| **Higher outer loop gains (Q_pos=10, Q_vel=5)** | Worse: faster divergence, tilt 89° | More aggressive position correction → larger gimbal commands |
| **Increasing gimbal rate limit to 60°/s** | Still fails (78m downrange) | Authority limit (30°) not rate limit is the bottleneck |
| **Crossrange constraint in SCvX** | Helps reference but doesn't fix control | SCvX assumes zero gimbal; true plant needs gimbal |
| **Reducing outer loop gains (Q_pos=0.1, Q_vel=0.05)** | Still saturates (123m downrange) | Even small corrections need gimbal >30° over time |

**Key Insight:** The SCvX reference is dynamically inconsistent with the true plant. SCvX assumes attitude = thrust direction (zero gimbal), but the true plant has 10m engine offset requiring gimbal for attitude control. The TV-LQR can't track an attitude that assumes zero gimbal while the plant needs 30°+ gimbal.

---

## 5. Known Leftovers / Inconsistencies

| Issue | Location | Impact |
|-------|----------|--------|
| **TVLQRConfig API mismatch** | `src/rlv_gnc/simulation/scheduler.py` line 183 | Passes `Q_att`, `Q_omega`, `R_gimbal` which don't exist in new TVLQRConfig — breaks Steps 12, 13 |
| **Step 07 Jacobians** | `walkthrough/step_07_jacobians.py` | Calls `tvlqr.linearize_dynamics()` but method renamed to `linearize_outer_dynamics()` |
| **Step 01 Conventions** | `walkthrough/step_01_conventions.py` | Crashes: `rigid_body_ode` expects 14-state but gets 13-state |
| **Step 08 LCvX** | `walkthrough/step_08_lcvx_3dof.py` | Uses different initial conditions (1000m alt, 1000m downrange) vs vehicle.yaml (200m, 50m) |
| **Gimbal limit inconsistency** | `configs/vehicle.yaml` vs code comments | Config says 30°; some comments say 15° — use 30° |
| **SCvX virtual control large** | Step 09 output: ||w||₁ = 506 | SCvX heavily relaxed; trust region / virtual weight may need tuning |

---

## 6. run_all.sh Output Summary (Logs/SUMMARY.txt)

```
STEP 00: Environment Verification      FAIL/WARN (Python 3.12 vs 3.11, env vars not set)
STEP 01: Frame & Quaternion Conventions  ERROR (crash: state dimension mismatch)
STEP 02: Vehicle Configuration Sanity   PASS
STEP 03: Free-Fall Dynamics Verification  PASS
STEP 04: Hover Control                  PASS
STEP 05: Mass and Rocket Equation       PASS
STEP 06: Conservation Laws              PASS
STEP 07: Jacobian Verification          ERROR (API mismatch: linearize_dynamics vs linearize_outer_dynamics)
STEP 08: LCvX 3-DOF Guidance            FAIL (initial conditions infeasible)
STEP 09: SCvX 6-DOF Guidance            FAIL (virtual control 506, prop error 1619m)
STEP 10: Controller on SCvX Trajectory  FAIL (gimbal saturation, 123m downrange)
STEP 11: MEKF Navigation Filter         FAIL (pos err 62m, NEES 1.9M vs 9)
STEP 12: Closed-Loop Nominal            ERROR (TVLQRConfig API mismatch: Q_att)
STEP 13: Monte Carlo Smoke              ERROR (same API mismatch)
```

---

## 7. What To Do Next

### Option A: Fix SCvX Reference to Match True Plant (Recommended)
The SCvX 6-DOF optimization should include gimbal as a decision variable and model the true moment generation:
- Add gimbal to SCvX state/control
- Model `M = r_engine × T_body(gimbal)` in dynamics constraints
- This makes SCvX reference dynamically consistent with true plant
- TV-LQR then tracks a feasible attitude trajectory

### Option B: Redesign TV-LQR Inner Loop
Instead of tracking q_ref (which assumes zero gimbal):
- Compute **q_des** from desired thrust direction: `q_des = quat_between_vectors([1,0,0], thrust_dir_des_B)`
- Track q_des with PD feedback
- Feedforward gimbal from outer loop accel correction
- This is what `debug_longer.py` did successfully (165m downrange with 1 iteration SCvX)

### Option C: Modify Vehicle / Constraints
- Increase gimbal authority beyond 30° (vehicle design change)
- Reduce engine offset from 10m (reduces moment arm, needs less gimbal)
- Increase control rate from 50Hz to 100Hz+

### Immediate Fixes Needed for Other Steps:
1. **Fix TVLQRConfig API** in `scheduler.py` — remove `Q_att`, `Q_omega`, `R_gimbal`; use new param names
2. **Fix Step 07** — call `linearize_outer_dynamics` not `linearize_dynamics`
3. **Fix Step 01** — pass correct 14-state to `rigid_body_ode` (add mass)
4. **Fix Step 08** — use vehicle.yaml initial conditions (200m alt, 50m downrange)

---

## Current Best Working Configuration (from debug_longer.py)

```python
# TVLQRConfig that achieved 165m downrange (not <10m but stable):
TVLQRConfig(
    Q_pos=10.0, Q_vel=5.0,
    Kp_gimbal=20.0, Kd_gimbal=5.0,
    R_thrust=0.01, R_thrust_vec=0.1,
    control_rate=50.0,
    terminal_cost_boost=1.0
)
# With 1 SCvX iteration, q_des tracking (not q_ref), direct gimbal command
```

**The fundamental blocker:** SCvX reference assumes zero gimbal. TV-LQR cannot track it with 30° gimbal limit. Either SCvX must model gimbal, or TV-LQR must track q_des (computed from thrust direction) not q_ref.