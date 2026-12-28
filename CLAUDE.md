# RLV 6-DOF Vertical Landing GNC Simulator (Python)
Goal: portfolio-quality GNC simulator, explainable end to end. Quality over speed, no deadline.
Status & history: docs/dev/SESSION_HANDOFF.md. Read its LAST section first; append a new section at the end of every session.

## Repo & environment (hard rules)
- The only repo is C:\PROJECTS\Categorized_Projects\GNC_Project\rlv-gnc (branch overnight-fixes).
  Never read or edit copies under OneDrive or PROJECTS_OLD.
- Run everything through uv with a non-GUI plot backend: `MPLBACKEND=Agg uv run ...`.
  Never call plt.show(); save figures to files.
- Never commit secrets (.env, keys). runs/ is git-ignored (Monte Carlo results, logs).
- Do not run git switch / stash / reset / rebase / push. The user does branch operations.
- No single foreground command longer than 5 minutes. Long jobs (Monte Carlo) are launched by the user in Git Bash.

## Conventions (change only together with docs/formulas_s11.md)
- Inertial frame UEN (x Up, y East, z North), flat Earth, gravity g_I = [-g0, 0, 0].
- Body frame: x along the nose. Engine at r_T = [-10, 0, 0] m.
  Thrust in body frame T_B = [T, T*gim0, T*gim1]; torques My = +10*T*gim1, Mz = -10*T*gim0.
- Quaternion q = q_I<-B (rotates body vectors into the inertial frame), Hamilton, scalar-first.
  C_IB = quat_to_dcm(q). Normalize after every propagation or update.
- Plant state (14): [r(0:3), v(3:6), q(6:10), omega_B(10:13), m(13)]. SI units everywhere.
- Rates: plant and IMU 500 Hz (RK4), control 50 Hz, GNSS 5 Hz, radar altimeter 20 Hz.
- MEKF error state (15): [dr, dv, dtheta, db_a, db_g]. Error convention e = x_true - x_est,
  q_true = q_est (x) dq(dtheta). Radar measures slant range rho = h / C_IB[0,0].
- Nav timing: predict t_{k-1} -> t_k with the IMU sample from the START of the interval,
  then apply measurements stamped t_k, then log at t_k.
- docs/formulas_s11.md is authoritative for MEKF signs. PDF text exports of the Formulas doc drop minus signs: never use them.

## How to work
1. Think before coding: state assumptions; if several interpretations exist, list them.
   If unclear and the user is present, ask. If running unattended, pick the safest reading,
   record it in SESSION_HANDOFF.md, and continue.
2. Math first: for new dynamics, filters or guidance, write the derivation (LaTeX/Markdown in docs/) before code.
3. Simplicity: minimum code that solves the task; no speculative features or config.
   Docstrings, type hints, tests and the existing module layout are NOT optional.
4. Surgical changes: touch only what the task needs; match existing style; mention unrelated
   issues instead of fixing them. Remove only orphans YOUR change created, unless the task is cleanup.
5. Verify: turn each task into a check (test, NEES band, touchdown criteria) and loop until it passes.
   Tests must CALL production functions, never copy their formulas. Tests must assert, never return a bool.
   Plan multi-step work as: step -> verify: check.
6. Context: read only the files and sections needed (offset/limit); don't re-read whole files.
7. Never loosen a tolerance, threshold or test, and never tune gains / Q / R, to make a result pass.
   Diagnose first with the smallest experiment that isolates the cause, then fix the root cause.
8. Report only numbers printed by a command you ran in this session. Copy tables; never write numbers from memory.
9. Time-box: if you have been thinking for 15 minutes without writing a file, write the smallest
   working version, run it, and report what you have.
10. End of every task: run the full test suite (0 failed), commit with a clear message, append a short
    section to docs/dev/SESSION_HANDOFF.md (what changed, commands run, results copied from output,
    open issues), then tell the user: "Task done. Start a fresh session with /clear."

## Commands
- Full test suite (must be 0 failed):  MPLBACKEND=Agg uv run pytest -q 2>&1 | tail -3
- Nominal landing:                     MPLBACKEND=Agg uv run python walkthrough/step_10_controller_on_lcvx.py
- MEKF offline consistency (NEES):     MPLBACKEND=Agg uv run python walkthrough/step_11_mekf.py
- Failure cases:                       MPLBACKEND=Agg uv run python walkthrough/step_13_failures.py
- Monte Carlo (user launches, ~8 min): MPLBACKEND=Agg uv run python scripts/run_mc.py --num-runs 100
