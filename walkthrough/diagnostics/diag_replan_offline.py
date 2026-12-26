#!/usr/bin/env python
"""
T12 verify: offline LCvx re-plan from the seed-0 truth log.

Re-plans at t = 5, 10, 20, 30 s from the seed-0 truth state (position,
velocity, mass) via run_single_mc (return_full_result=True, no copies) and
checks:

  - every replan succeeds
  - each solve takes < 1.0 s (solver time limit)
  - the new reference starts at the given state (position+velocity error < 0.01 m)

Prints a table of times. Exits non-zero if any check fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

from run_mc import run_single_mc  # noqa: E402

from rlv_gnc.core.config import load_config  # noqa: E402
from rlv_gnc.guidance.replanner import GuidanceReplanner, ReplanConfig  # noqa: E402


def nearest_index(t_arr: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(t_arr - t)))


def main() -> None:
    seed = 0
    print(f"Generating seed-{seed} truth log via run_single_mc(return_full_result=True)...")
    result = run_single_mc(seed, return_full_result=True)
    assert result.passed, (
        f"seed {seed} did not pass: speed={result.v_vert:.2f} "
        f"horiz_err={result.horiz_err:.2f} tilt={result.tilt:.2f}"
    )

    truth = result.truth_log
    assert truth is not None and "t" in truth, "seed-0 run has no truth log"
    t_arr = truth["t"]
    r_arr = truth["r_I"]
    v_arr = truth["v_I"]
    m_arr = truth["mass"]

    t_f_original = float(result.lcvx_tf)
    print(
        f"Seed {seed}: landed t={result.contact_time:.2f}s, "
        f"speed={np.linalg.norm([result.v_vert, result.v_horiz]):.2f} m/s, "
        f"LCvX t_f={t_f_original:.2f}s"
    )

    cfg = load_config()
    replanner = GuidanceReplanner(
        ReplanConfig(t_f_original=t_f_original),
        cfg.vehicle, cfg.environment, cfg.guidance,
    )

    print(f"\n{'t_now[s]':>8} {'t_go[s]':>8} {'success':>8} {'solve_time[s]':>14} {'start_err[m]':>12}")
    print("-" * 58)

    all_ok = True
    for t_now in (5.0, 10.0, 20.0, 30.0):
        i = nearest_index(t_arr, t_now)
        r = r_arr[i]
        v = v_arr[i]
        m = float(m_arr[i])

        out = replanner.replan(r, v, m, t_now)

        if out["trajectory"] is not None:
            rp = out["trajectory"].interpolate(0.0)
            start_err = float(np.linalg.norm(rp.r_I - r) + np.linalg.norm(rp.v_I - v))
        else:
            start_err = float("nan")

        ok = bool(out["success"]) and out["solve_time"] < 1.0 and start_err < 0.01
        all_ok &= ok

        print(f"{t_now:8.1f} {out['t_go']:8.1f} {str(out['success']):>8} "
              f"{out['solve_time']:14.4f} {start_err:12.6f}")

    assert all_ok, "Not all replans succeeded within the limits"
    print(
        f"\nPASS: all 4 replans succeeded, each solve < 1.0 s, "
        f"reference start error < 0.01 m (t_f_original={t_f_original:.2f}s)"
    )


if __name__ == "__main__":
    main()
