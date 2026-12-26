#!/usr/bin/env python
"""
T13 verify: closed-loop LCvx re-planning via simulate_landing(replan_period=2.0).

1. Seed 0 with replan_period=2.0 must still PASS (touchdown speed/horiz/tilt).
2. Seeds 1, 6, 48, 55, 66, 93, 95, 96: run each WITHOUT re-planning (baseline) and
   WITH replan_period=2.0 via run_single_mc (return_full_result=True), printing
   speed / horiz / tilt BEFORE vs AFTER plus re-plan statistics.

Does NOT run the 100-run Monte Carlo.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

from run_mc import run_single_mc  # noqa: E402

FAILED_SEEDS = [1, 6, 48, 55, 66, 93, 95, 96]
REPLAN_PERIOD = 2.0  # s


def run(seed: int, replan_period: float | None):
    t0 = time.perf_counter()
    result = run_single_mc(seed, return_full_result=True, replan_period=replan_period)
    return result, time.perf_counter() - t0


def fmt(r) -> str:
    speed = float(np.hypot(r.v_vert, r.v_horiz))
    return f"speed={speed:.2f} horiz={r.horiz_err:.2f} tilt={r.tilt:.2f} pass={r.passed}"


def main() -> None:
    # 1. Seed 0 must still PASS with re-planning
    result, wall = run(0, REPLAN_PERIOD)
    print(f"Seed 0 with replan_period={REPLAN_PERIOD}s ({wall:.1f}s wall): "
          f"{'PASS' if result.passed else 'FAIL'}: {fmt(result)}")
    assert result.passed, f"Seed 0 failed with replan_period={REPLAN_PERIOD}s"

    # 2. Failed seeds: baseline vs re-planning
    print(f"\n{'seed':>5} | {'BEFORE (no replan)':>30} | {'AFTER (replan 2.0s)':>30} | "
          f"{'replans / fails / max solve [s]':>34}")
    print("-" * 110)
    for seed in FAILED_SEEDS:
        before, _ = run(seed, None)
        after, wall = run(seed, REPLAN_PERIOD)
        stats = (f"{after.replan_count} / {after.replan_failures} / "
                 f"{after.replan_max_solve_time:.3f}")
        print(f"{seed:>5} | {fmt(before):>30} | {fmt(after):>30} | {stats:>34}")

    print(f"\nDONE: seed 0 PASS with replan_period={REPLAN_PERIOD}s; "
          f"BEFORE vs AFTER table printed above for seeds {FAILED_SEEDS}")


if __name__ == "__main__":
    main()
