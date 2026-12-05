# Session Handoff Document

**Date:** 2026-12-06  
**Project:** RLV GNC (6-DOF Rocket Landing)  
**Current Walkthrough Step:** Step 10 (Cascade Controller on LCvX 3-DOF Trajectory) — **FAILING**

---

## 1. What We Were Working On

**Goal:** Fix Step 10 closed-loop simulation (cascade controller tracking LCvX 3-DOF reference with true state) to achieve <10m downrange error, <5 m/s touchdown speed, <5° tilt.

**Exact Problem:** The cascade controller causes tumbling at t≈9s. A planar simulation with the same numbers does NOT tumble (max gimbal 2.1°), so it is an implementation bug between controller and plant, most likely a sign/axis/damping-sign mismatch.

---

## 2. Current Verified State

| Component | Status | Notes |
|-----------|--------|-------|
| Physics (steps 03–06) | **PASS** | Verified via walkthrough |
| LCvX 3-DOF Guidance | **PASS** | Uses FOH discretization + tilt-rate constraint (lcvx_3dof.py); trajectory.py interpolates reference linearly |
| Cascade Controller | **Linear tests PASS** | Outer loop: ω_outer=0.2 rad/s, ζ=0.8 → Kp=0.04, Kv=0.32. Inner loop PD: ω_n≈0.707, Kp=1.0, Kd=2.263, ω_des=0. Bandwidth-separation check passes |
| Step 10 (controller tracking LCvX, true state) | **FAILS** | Tumbles at t≈9s |

---

## 3. Known Test Issues

1. **tests/test_cascade_signs.py** uses `return bool` instead of `assert` — those 7 "passing" sign tests never checked anything.
2. **6 stale tests** after API refactor (13→14 states, renamed methods, TVLQRConfig fields).
3. **4 guidance tests** using infeasible start (1000m alt / 1000m downrange, outside glide-slope cone) and config.py defaults (thrust_min=0) instead of vehicle.yaml.
4. **SCvX (step 09)** and **MEKF (step 11)** are still broken; not being worked on yet.

---

## 4. Tasks for This Session

1. Overwrite docs/SESSION_HANDOFF.md with this state (short, clear sections).
2. Create CLAUDE.md in the repo root with rules (see below).
3. Fix tests/test_cascade_signs.py: replace every `return cond` with `assert cond, "<message with numbers>"`.
4. Run `uv run pytest tests/test_cascade_signs.py -v` and paste output UNCHANGED.
5. Commit: "docs: refresh handoff + CLAUDE.md; tests: real asserts in sign tests".
6. Stop after that.

---

## 5. Rules for This Session (CLAUDE.md)

- Work bottom-up; never move on while a lower walkthrough step fails.
- Never tune gains/limits/filters or disable loops to hide a bug.
- Max 3 attempts per hypothesis, max 6 sim runs per task; then stop and update docs/SESSION_HANDOFF.md.
- Logic lives in src/, never in walkthrough/ scripts.
- Tests use assert, never return.
- One bug fix per commit, with a test.