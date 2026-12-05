#!/usr/bin/env python
"""
STEP 13: Monte Carlo Smoke Test (5 runs, 2 workers)
====================================================

What we are checking: Run 5 Monte Carlo simulations in parallel (2 workers) on
Windows to prove multiprocessing works. Just a smoke test - not statistical.

Why it matters for landing a rocket: Monte Carlo validates robustness across
uncertainties (winds, sensor noise, mass variations). Parallel execution on
Windows requires proper `if __name__ == "__main__"` guard.

Key equations: N/A (smoke test)
"""
from __future__ import annotations
import sys
import os
import time
import multiprocessing
from pathlib import Path

# Ensure proper multiprocessing on Windows
if __name__ == "__main__":
    multiprocessing.freeze_support()

import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS
)


def run_single_mc(seed: int, t_final: float = 20.0) -> dict:
    """Run a single Monte Carlo simulation."""
    # Import inside function for Windows multiprocessing
    from rlv_gnc.core.config import load_config
    from rlv_gnc.simulation.scheduler import run_closed_loop_simulation

    np.random.seed(seed)
    log = run_closed_loop_simulation(
        config_path="configs/vehicle.yaml",
        seed=seed
    )

    final_pos = log.true_state[-1, 0:3]
    final_vel = log.true_state[-1, 3:6]
    speed = np.linalg.norm(final_vel)
    downrange = np.sqrt(final_pos[1]**2 + final_pos[2]**2)

    from rlv_gnc.core.quaternion import quat_to_dcm
    q = log.true_state[-1, 6:10]
    C_IB = quat_to_dcm(q)
    tilt = np.degrees(np.arccos(np.clip(C_IB[0, 0], -1, 1)))

    return {
        "seed": seed,
        "success": speed < 5.0 and downrange < 10.0 and tilt < 5.0,
        "speed": speed,
        "downrange": downrange,
        "tilt": tilt,
        "final_alt": final_pos[0],
        "time": log.time[-1]
    }


def main() -> int:
    print_banner(
        13, "Monte Carlo Smoke Test",
        "Run 5 MC simulations with 2 parallel workers on Windows",
        "Validates multiprocessing works; MC needed for statistical robustness",
        "N/A (smoke test)"
    )

    all_passed = True

    # --- 1. Check multiprocessing setup ---
    print("\n  1. Multiprocessing Environment:")
    print(f"    CPU count: {multiprocessing.cpu_count()}")
    print(f"    Start method: {multiprocessing.get_start_method(allow_none=True)}")

    # --- 2. Run Monte Carlo ---
    print("\n  2. Running 5 Monte Carlo simulations (2 workers)...")
    n_runs = 5
    n_workers = 2
    seeds = [42 + i * 100 for i in range(n_runs)]
    t_final = 20.0

    start_time = time.time()

    # Use ProcessPoolExecutor for true parallelism
    from concurrent.futures import ProcessPoolExecutor, as_completed

    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(run_single_mc, seed, t_final): seed for seed in seeds}
        for future in as_completed(futures):
            seed = futures[future]
            try:
                result = future.result()
                results.append(result)
                status = "SUCCESS" if result["success"] else "FAIL"
                print(f"    Seed {seed}: {status} | speed={result['speed']:.1f} m/s, "
                      f"dr={result['downrange']:.1f} m, tilt={result['tilt']:.1f} deg")
            except Exception as e:
                print(f"    Seed {seed}: ERROR - {e}")
                all_passed = False

    elapsed = time.time() - start_time
    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/n_runs:.1f}s per run)")

    # --- 3. Statistics ---
    print("\n  3. Monte Carlo Statistics (5 runs - NOT statistically significant):")
    speeds = [r["speed"] for r in results]
    downranges = [r["downrange"] for r in results]
    tilts = [r["tilt"] for r in results]
    success_rate = sum(r["success"] for r in results) / len(results) * 100

    print(f"    Speed: mean={np.mean(speeds):.1f}, std={np.std(speeds):.1f}, "
          f"min={np.min(speeds):.1f}, max={np.max(speeds):.1f} m/s")
    print(f"    Downrange: mean={np.mean(downranges):.1f}, std={np.std(downranges):.1f} m")
    print(f"    Tilt: mean={np.mean(tilts):.1f}, std={np.std(tilts):.1f} deg")
    print(f"    Success rate: {success_rate:.1f}%")

    print_result("All runs completed", len(results), n_runs)
    if len(results) < n_runs:
        all_passed = False
        print_fail_causes([
            "Multiprocessing failed on Windows",
            "Check if __name__ == '__main__' guard in run_mc.py and this script",
            "Pickling error: functions/classes must be importable"
        ])

    # --- 4. Quick plot ---
    print("\n  4. Saving MC smoke test plot...")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(f"Monte Carlo Smoke Test ({n_runs} runs, {n_workers} workers)")

    ax = axes[0, 0]
    ax.bar(range(n_runs), speeds, color=['g' if r['success'] else 'r' for r in results])
    ax.axhline(5, color='k', linestyle='--', label='5 m/s target')
    ax.set_xlabel('Run')
    ax.set_ylabel('Touchdown Speed [m/s]')
    ax.set_title('Touchdown Speed')
    ax.legend()
    ax.grid(True)

    ax = axes[0, 1]
    ax.bar(range(n_runs), downranges, color=['g' if r['success'] else 'r' for r in results])
    ax.axhline(10, color='k', linestyle='--', label='10 m target')
    ax.set_xlabel('Run')
    ax.set_ylabel('Downrange Error [m]')
    ax.set_title('Downrange Error')
    ax.legend()
    ax.grid(True)

    ax = axes[1, 0]
    ax.bar(range(n_runs), tilts, color=['g' if r['success'] else 'r' for r in results])
    ax.axhline(5, color='k', linestyle='--', label='5 deg target')
    ax.set_xlabel('Run')
    ax.set_ylabel('Tilt [deg]')
    ax.set_title('Touchdown Tilt')
    ax.legend()
    ax.grid(True)

    ax = axes[1, 1]
    success_labels = ['Success' if r['success'] else 'Fail' for r in results]
    colors = ['g' if r['success'] else 'r' for r in results]
    ax.bar(success_labels, [1]*len(success_labels), color=colors)
    ax.set_ylabel('Count')
    ax.set_title(f'Success Rate: {success_rate:.0f}%')
    ax.grid(True)

    plt.tight_layout()
    save_plot(fig, "step_13_monte_carlo.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Monte Carlo multiprocessing works")
        return 0
    else:
        print("  OVERALL: FAIL - Monte Carlo issues")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())