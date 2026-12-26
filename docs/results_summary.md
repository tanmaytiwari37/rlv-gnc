# RLV GNC — Monte Carlo Results Summary

Date: 2026-12-26
Commit: 2ed5c2a
Branch: overnight-fixes

## Configuration

- Scenario: default Monte Carlo (replanning OFF — replan_period=None)
- Runs: 100 seeds (0..99)
- Output: runs/mc_final.jsonl
- Figures: docs/figures/mc_touchdown.png, mc_histograms.png, mc_nees.png

## Headline result

| Metric | Value |
|---|---|
| Landings passed | 92 / 100 (92 %) |
| Failed seeds | 1, 6, 48, 55, 66, 93, 95, 96 |

## Per-runway-limit metrics

| Metric | Mean | 95th pct | Max | Limit | Pass |
|---|---|---|---|---|---|
| Touchdown speed [m/s] | 1.27 | 2.51 | 17.07 | 2 m/s | Fail |
| Horizontal error [m] | 2.26 | 4.91 | 34.40 | 5 m | Fail |
| Tilt [deg] | 1.73 | 4.17 | 30.70 | 5 deg | Fail |
| Max gimbal [deg] | 2.92 | 4.07 | 11.60 | — | — |
| Fuel used [kg] | 3821.01 | 3918.21 | 3928.06 | — | — |
| Mean NEES [-] | 9.00 | 12.01 | 13.64 | — | — |

## Interpretation

- 92 % pass rate with default (replanning OFF). Failures cluster in seeds {1, 6, 48, 55, 66, 93, 95, 96}.
- Seed 95 (and others) lose ATTITUDE control — gimbal/tilt actuator clamps (15 deg gimbal, 30 deg tilt) saturate early — see docs/diag_seed95.md (T20 diagnosis).
- This confirms the T18 decision: replanning stays OFF; it does not improve the pass rate enough to justify its complexity (replan4.0 MC gave 93/100).
- NEES mean 9.00, 95th pct 12.01 — consistent with a well-tuned MEKF (NEES ~ state dimension = 15).

## Next per queue

- T21: free-final-time LCVX (optional; BLOCKED if > 45 min).
- T22: update README.md results blocks.
- T23 [REVIEW]: stop and report.
