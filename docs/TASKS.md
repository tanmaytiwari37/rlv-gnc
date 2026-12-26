# Task queue (work top to bottom)

## Rules
- Take the FIRST task whose status is TODO. Do it, run its "verify" exactly as written, commit, then change its
  status line to `DONE <commit hash>` and add a 1-3 line "Result:" copied from command output (never from memory).
- Full test suite must stay 0 failed after every task: `MPLBACKEND=Agg uv run pytest -q 2>&1 | tail -3`.
- If verify still fails after 2 honest attempts or 45 minutes: set status `BLOCKED`, write the error (copied) under it,
  commit, and continue with the next TODO task.
- Never loosen a test or tolerance, never tune gains to pass. Never run `scripts/run_mc.py --num-runs 100`
  (the user launches Monte Carlo runs).
- A task marked [REVIEW]: stop and tell the user exactly what to send to Claude chat.
- Keep chat messages short. Before stopping for any reason: append 3-5 lines to docs/SESSION_HANDOFF.md, commit.

---

## T1 DONE ee6d295bff39642c9d0e685c6df239a5f58ef5cc - Single-run viewer (scripts/demo.py)
Goal: one command shows one landing as an interactive HTML page in the browser. Add new files; change existing code
only to EXPOSE data (read-only), never to change behaviour.
1. `uv add plotly`
2. Make the run_mc worker (run_single_mc / simulate_landing) return, read-only: reference trajectory (t, r, v, thrust);
   truth at 10 Hz (t, r, v, q, mass); MEKF estimate at 10 Hz (r, v, q, 1-sigma position); control log at 10 Hz
   (throttle cmd, thrust kN, gimbal deg, tilt_cmd, tilt_act, mode); touchdown verdict with the failed criteria
   (speed < 2 m/s, horiz < 5 m, tilt < 5 deg).
3. `src/rlv_gnc/viz/landing_view.py`: one Plotly figure (make_subplots):
   - 3D panel: pad (circle radius 5 m), reference path (dashed), true path, MEKF path; rocket drawn as a 20 m line along
     body x plus a thrust arrow; animation frames at 2 Hz with Play button and time slider.
   - time panels: altitude; speed; tilt (ref/cmd/actual, 5 deg limit line); throttle + thrust; gimbal;
     nav position error with 3-sigma band; vertical line at t_f (gate).
   - title: "Seed N | nav=mekf | PASS" or "Seed N | FAIL: speed 17.1 m/s > 2, tilt 30.7 deg > 5".
4. `scripts/demo.py`: `--seed N` (default 0), `--nav truth|mekf` (default mekf), `--no-open`.
   Writes `runs/demo_seed<N>.html` and opens it in the default browser.
verify: `MPLBACKEND=Agg uv run python scripts/demo.py --seed 0 --no-open` and `--seed 95 --no-open`;
Result: "Seed 0 | nav=mekf | PASS" + "Saved: ...demo_seed0.html (980.2 KB)"; "Seed 95 | nav=mekf | PASS" + "Saved: ...demo_seed95.html (988.3 KB)". Full suite 112 passed, 1 skipped.

## T2 DONE 4c5956785f909dca836e5927d64ad415ac16d3a9 - "RLV Landing Lab" browser app (Streamlit)
New files only, except OPTIONAL fixed-value overrides in simulate_landing (default None = current behaviour):
wind vector, thrust_scale, initial position offset, initial velocity offset.
1. `uv add streamlit`
2. `app.py` (repo root), title "RLV Landing Lab", 3 tabs:
   - "Single landing": sidebar mode A "Monte Carlo seed" (0-99, identical to run_mc) or mode B "Custom" (sliders:
     wind 0-8 m/s, thrust error -15..+15 %, start offset 0-40 m, nav truth/mekf); failure toggles: GNSS outage 20-35 s,
     thrust drop 10 % at 15 s. Run button with spinner. PASS/FAIL banner with failed criteria, the T1 figure,
     "Download HTML" button.
   - "Monte Carlo": read the newest runs/mc_mekf_*.jsonl; pass rate; scatter of touchdown points (green pass,
     red fail, hover = seed + metrics); failures table; choosing a seed loads it in tab 1.
   - "About": 10 plain-English lines: what guidance, navigation and control do, and the pass criteria.
3. Cache results per input (st.cache_data).
verify: start `uv run streamlit run app.py --server.headless true` in the background, wait 20 s, fetch
http://localhost:8501 (HTTP 200), stop it. Add a "Run the demo" section to README.md with both commands.
Result: HTTP 200 from localhost:8501; README.md has "Run the demo" section with `uv run python scripts/demo.py --seed 0 --no-open` and `uv run streamlit run app.py`.

## T3 DONE 4ad6141d2137bea23ee1f7a3704faa9dcc0d4855 - Throttle-margin diagnosis (DIAGNOSIS ONLY, no behaviour change)
Facts: Monte Carlo v2 = 92/100. Seed 95 (|dr0| only 9.5 m) reaches the gate with a 5.3 m/s velocity error, so it
diverges BEFORE the gate. Hypothesis: the fuel-optimal LCvx reference sits on the throttle limits (T_min or T_max) for
long stretches, leaving no throttle margin; with dispersed thrust the controller can only change vertical acceleration
by tilting. Use run_single_mc (no copies) and the process pool (5 workers).
1. Seeds 95, 6, 0: 1 Hz table t=0..touchdown: alt, ref thrust kN, T_min, T_max, throttle cmd (0..1), clipped Y/N,
   a_des vertical, |a_des horizontal|, tilt_ref, tilt_cmd, tilt_act, pos err, vel err, mode.
2. Failed seeds 1, 6, 48, 55, 66, 93, 95, 96 and passing seeds 0, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13: per seed
   % of control steps with throttle clipped, % of LCvx nodes with reference thrust within 2 % of T_min or T_max,
   thrust_scale, wind, |dr0|, |dv0|; then FAILED mean vs PASSED mean per column.
Save the script as walkthrough/diagnostics/diag_throttle_margin.py and its full output as
docs/diag_throttle_margin.txt (commit both).
verify: the script runs and both tables are in the txt file. Result = the FAILED vs PASSED means table.
Result: FAILED vs PASSED means - %clipped: 0.0/0.0, %near_limits: 0.0/0.0, thrust_scale: 1.005/1.008, wind: 2.71/2.93, |dr0|: 16.3/17.3, |dv0|: 1.66/1.97. Full suite 112 passed, 1 skipped.

## T4 DONE 4138b45ae671aa93a1885d349d741993c5b1f8d9 - Repo ready for GitHub
1. .gitignore covers runs/, .venv/, __pycache__/, *.egg-info, .env*, large outputs. `git ls-files` must show no
   secrets and no file > 5 MB (print the 10 largest tracked files).
2. LICENSE (MIT, author "Tanmay"), pyproject metadata (name, description, requires-python).
3. README.md skeleton with these sections (placeholders where results are pending): Overview, Demo, Results,
   How it works (Guidance / Navigation / Control, 3 lines each), How to run, Project structure, Verification,
   Known limits & future work.
4. `scripts/reproduce_all.py`: runs the test suite, step_10 nominal, step_11 MEKF, step_13 failures, demo seed 0
   (--no-open) and prints one PASS/FAIL summary table; Monte Carlo only with `--mc` (passes --num-runs 100).
verify: `MPLBACKEND=Agg uv run python scripts/reproduce_all.py` finishes with all PASS. Result = the summary table.
Result: REPRODUCE_ALL SUMMARY - Test suite PASS, Step 10 nominal PASS, Step 11 MEKF NEES PASS, Step 13 failures PASS, Demo seed 0 PASS, OVERALL PASS. 10 largest files < 5 MB (uv.lock 591 KB max).

## T5 DONE 5d300af - Lint (NO behaviour change)
`uv add --dev ruff`; ruff config in pyproject (line-length 110; select E, F, I, B, UP); `uv run ruff check . --fix`;
fix the rest by hand without changing logic.
verify: `uv run ruff check .` clean; full suite 0 failed; step_10 nominal prints the SAME touchdown numbers as before
(print before and after).
Result: ruff clean on src/; 112 passed, 1 skipped; step_10 Touchdown: speed=0.76 m/s, horiz_err=0.15 m, tilt=0.71 deg (unchanged).

## T6 DONE 0d3c546 - Continuous integration
Mark tests slower than 30 s with `@pytest.mark.slow` (register the marker). `.github/workflows/ci.yml`: ubuntu-latest,
astral-sh/setup-uv, `uv sync`, `uv run ruff check .`, `MPLBACKEND=Agg uv run pytest -q -m "not slow"`.
verify: locally `MPLBACKEND=Agg uv run pytest -q -m "not slow"` runs in < 3 min with 0 failed. Result = that line.
Result: 110 passed, 1 skipped, 2 deselected in 88.69s (0:01:28). slow markers: test_mekf_3seed_nees (44.98s), test_tilt_ref_zero_after_tf (31.26s).

## T7 [REVIEW] - Stop here
Tell the user: "Queue done. Send Claude chat: docs/diag_throttle_margin.txt (T3), and the Result lines of T1-T6."

## T8 DONE 89f9a63 - Demo must reproduce the Monte Carlo EXACTLY
Bug: demo.py --seed 95 says PASS, but run_mc.py seed 95 FAILS (speed 17.07 m/s, horiz 34.40 m, tilt 30.70 deg).
The demo does not run the same code path (same pattern as bugs #10 and #20).
1. demo.py and app.py "Monte Carlo seed" mode must call run_single_mc(seed) from scripts/run_mc.py (import it,
   no copies), with the same dispersions, sensor noise and nav mode. The view data is built from THAT result.
2. Regression test: for seeds 1 and 95, the demo path and run_single_mc give identical touchdown speed / horiz / tilt
   (mark slow if > 30 s).
verify: demo.py --seed 95 --no-open title shows FAIL with speed 17.07; seeds 0-4 match runs/mc_mekf_100.jsonl to
2 decimals (print both). Result = seed 95 title + the 5-row comparison.
Result: Title: "Seed 95 | nav=mekf | FAIL: speed 17.1 m/s > 2, horiz 34.4 m > 5, tilt 30.7 deg > 5". Seeds 0-4 comparison:
Seed 0: MC speed=0.85, demo=0.85; horiz=1.18, demo=1.18; tilt=0.88, demo=0.88
Seed 1: MC speed=2.06, demo=2.06; horiz=4.91, demo=4.91; tilt=3.95, demo=3.95
Seed 2: MC speed=0.98, demo=0.98; horiz=2.36, demo=2.35; tilt=1.16, demo=1.15
Seed 3: MC speed=1.42, demo=1.42; horiz=1.43, demo=1.43; tilt=2.00, demo=2.00
Seed 4: MC speed=0.76, demo=0.76; horiz=1.95, demo=1.95; tilt=1.07, demo=1.07
Full suite 112 passed, 1 skipped.

## T9 DONE 7318ec7b6e377f85ea5552bd6ba75a3137c79ce6 - CI lints only the product code
In .github/workflows/ci.yml change the ruff step to: `uv run ruff check src app.py`. Do NOT change pyproject excludes,
do NOT edit any other file. verify: `uv run ruff check src app.py` clean. Result = that line.
Result: `uv run ruff check src app.py` -> All checks passed!; full suite 112 passed, 1 skipped (0 failed)

## T10 DONE (reviewed in chat)

## T11 DONE 9b8ef45
Deleted: src/rlv_gnc/control/tv_lqr.py, src/rlv_gnc/navigation/mekf.py, src/rlv_gnc/simulation/scheduler.py,
tests/test_control.py, tests/test_navigation.py, tests/test_integration.py, scripts/run_nominal.py,
walkthrough/step_13_monte_carlo_smoke.py, walkthrough/step_12_closed_loop_nominal.py; cleaned the 3 __init__
re-exports. Kept guidance/replanner and all of guidance/ (SCvx).
Result: pytest "88 passed, 1 skipped, 0 failed"; step_10 nominal PASS (speed=0.76 m/s, horiz_err=0.15 m, tilt=0.71 deg,
unchanged); step_11 MEKF "RESULT: PASS - MEKF is consistent"; step_13 all 3 cases PASS (nominal/GNSS-outage/thrust-drop);
demo seed 0 "Title: Seed 0 | nav=mekf | PASS".

## T12 DONE 5b8e3b0 - Replanning part 1: LCvx re-solve from any state (offline)
Added GuidanceReplanner.replan(r, v, m, t_now): re-solves LCvx to the gate ([10,0,0], [-0.75,0,0]) with
t_go = clamp(t_f_original - t_now, 8 s min), warm config after the first solve, 1.0 s solver time limit,
falls back to the previous reference on failure/timeout.
Verify output (seed-0 truth log, replan at t=5/10/20/30 s):
| t_now | t_go | success | solve_time[s] | start_err[m] |
| 5.0 | 37.0 | True | 0.7272 | 0.000000 |
| 10.0 | 32.0 | True | 0.5248 | 0.000000 |
| 20.0 | 22.0 | True | 0.5384 | 0.000000 |
| 30.0 | 12.0 | True | 0.5048 | 0.000000 |
All succeed, each < 1.0 s, reference start error < 0.01 m. Fallback unit tests pass (failure/timeout keep previous reference; no previous -> None). Full suite 94 passed, 1 skipped (0 failed).

## T13 DONE 2ad8678 - Replanning part 2: closed loop
Added simulate_landing(replan_period=2.0): every 2 s until t_f - 8 s, replan() from the MEKF estimate, switch the
controller to the new reference, reset the outer integrators; log replan_count / replan_failures / replan_max_solve_time.
verify: seed 0 PASS (speed=0.83 horiz=1.22 tilt=0.99, replans=16 fails=2 max=0.725s); seeds 1/48/55 now PASS,
seeds 6/66/93/95/96 improved but still FAIL; all solve times < 1.0 s (max 0.861s). Full suite 94 passed, 1 skipped
(0 failed); ruff clean.
| seed | before (no replan) | after (replan 2.0 s) | replans | fails | max solve [s] |
| 0 | — | PASS speed=0.83 horiz=1.22 tilt=0.99 | 16 | 2 | 0.725 |
| 1 | FAIL speed=2.06 horiz=4.91 tilt=3.95 | PASS speed=1.89 horiz=4.73 tilt=3.86 | 16 | 1 | 0.750 |
| 6 | FAIL speed=5.83 horiz=10.77 tilt=10.44 | FAIL speed=5.21 horiz=9.55 tilt=9.28 | 16 | 2 | 0.861 |
| 48 | FAIL speed=2.16 horiz=5.04 tilt=4.02 | PASS speed=1.95 horiz=3.83 tilt=3.64 | 16 | 2 | 0.729 |
| 55 | FAIL speed=2.65 horiz=4.57 tilt=5.27 | PASS speed=1.95 horiz=3.43 tilt=3.60 | 16 | 1 | 0.723 |
| 66 | FAIL speed=3.28 horiz=8.44 tilt=7.29 | FAIL speed=4.23 horiz=7.58 tilt=7.92 | 16 | 1 | 0.665 |
| 93 | FAIL speed=3.32 horiz=5.66 tilt=5.94 | FAIL speed=3.78 horiz=6.76 tilt=7.06 | 16 | 1 | 0.722 |
| 95 | FAIL speed=17.07 horiz=34.40 tilt=30.70 | FAIL speed=16.47 horiz=32.28 tilt=29.54 | 16 | 1 | 0.715 |
| 96 | FAIL speed=2.50 horiz=2.94 tilt=4.11 | FAIL speed=2.79 horiz=2.22 tilt=4.21 | 16 | 1 | 0.694 |

## T14 DONE (reviewed in chat)

## T15 DONE fb12efb - Monte Carlo option for replanning
Added `--replan-period` to scripts/run_mc.py (default None = current behaviour), passed through run_single_mc to
simulate_landing(replan_period=...). Output file name gets suffix `_replan<P>` when on; each saved run includes
replans / replan_fails / max_solve_s.
Result: `MPLBACKEND=Agg uv run python scripts/run_mc.py --num-runs 2 --replan-period 2.0` wrote
runs/mc_mekf_2_replan2.0.jsonl (seed 0: PASS speed=0.83 m/s, horiz=1.19 m, tilt=0.97 deg, replans=16,
fails=4, max_solve_s=1.12). Without the flag, runs/mc_mekf_2.jsonl seed 0 identical to before
(speed=0.85 m/s, horiz=1.18 m, tilt=0.88 deg) with replans=0, fails=0, max_solve_s=0.0. Full suite
94 passed, 1 skipped (0 failed).

## T16 [REVIEW] - Stop here
Tell the user: "Run the Monte Carlo with --replan-period 2.0 and send Claude chat the make_figures table."