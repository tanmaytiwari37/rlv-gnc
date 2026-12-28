# Walkthrough

Step-by-step verification of the RLV 6-DOF vertical-landing GNC simulator.
Each `step_*.py` is a standalone script (`PYTHONPATH=src MPLBACKEND=Agg uv run python walkthrough/step_NN_....py`)
that prints PASS/FAIL checks and saves figures to `logs/`. Run each with a 120 s timeout.

## Step index

| Step | Purpose | Status |
|------|---------|--------|
| `step_00_environment.py` | Python/packages/CPU/env-var check and Numba JIT warmup timing | FAIL/WARN (see below) |
| `step_01_conventions.py` | UEN/FRD frames, quaternion/DCM convention and rotation checks | PASS |
| `step_03_free_fall.py` | Free-fall dynamics vs analytic solution (500 vs 100 Hz IMU) | PASS |
| `step_04_hover.py` | Hover trim, vertical drift, gimbal sign/drift checks | PASS |
| `step_05_mass_and_rocket_eq.py` | Mass flow and rocket equation vs theory | PASS |
| `step_06_conservation.py` | Angular momentum / rotational energy conservation, quaternion normalization | PASS |
| `step_08_lcvx_3dof.py` | LCvX 3-DOF convex guidance solve and constraint check | PASS |
| `step_10_controller_on_lcvx.py` | Cascade controller tracking LCvX 3-DOF reference to touchdown | PASS (speed=0.76 m/s, horiz_err=0.15 m, tilt=0.71 deg) |
| `step_10b_dispersions.py` | 30-seed dispersion study — **milestone 2** | PASS (29/30 = 96.7%; seed 1008 FAIL, expected) |
| `step_11_diag_EF.py` | MEKF perfect-sensors (Task E) and noise-ablation (Task F) diagnostics | PASS (perfect-sensors Pos RMS 4.7e-05 m) |
| `step_11_mekf.py` | MEKF offline NEES consistency, 10 seeds | PASS (NEES in band [6.26, 27.49]) |
| `step_12_closed_loop_nav.py` | Closed-loop landing: truth vs MEKF nav (seed 0) + 30-case dispersion | PASS (30/30 = 100.0%; seed 0 truth vs mekf both pass; standalone run is slow by design ~30 simulations, allow several minutes) |
| `step_13_failures.py` | Failure cases: nominal, GNSS outage (20-35 s), thrust drop (15 s, 0.90x) | PASS (all 3 cases) |

### step_10b — milestone 2
`step_10b_dispersions.py` is the milestone-2 dispersion study; the expected result is **29/30 passing** (one seed, 1008, fails on horizontal error). This run reproduced 29/30 (96.7%).

## Notes

- `step_09_scvx_6dof.py` was moved to `walkthrough/experimental/step_09_scvx_6dof.py` — SCvX 6-DOF guidance, work in progress, known not to converge yet (see `walkthrough/experimental/README.md`).
- `walkthrough/step_11_diag.py` was removed: superseded by `walkthrough/step_11_mekf.py` (the radar Jacobian check it performed is now covered by `tests/test_radar_jacobian.py`, which passes with max relative error 1.9e-08 < 1e-5).
- `walkthrough/run_all.sh` still lists deleted/renamed steps (`step_02`, `step_07`, `step_09`, `step_11_diag`, `step_12_closed_loop_nominal`, `step_13_monte_carlo_smoke`) — it is stale; run steps individually instead (unrelated issue, left untouched).
- `step_00_environment` reports OVERALL: FAIL/WARN, but the two FAIL lines are false alarms: `print_result` compares against non-numeric expected values ("3.11+" for Python, ">= 4" for CPU cores) so Python 3.12 and 12 cores both flag FAIL although they satisfy the requirements. The six env-var WARNs (UV_PROJECT_ENVIRONMENT, NUMBA_CACHE_DIR, OMP_NUM_THREADS, ...) are by design (not set on this machine). None of these is a deleted module or stale path, so the script was left untouched per the task instructions.
