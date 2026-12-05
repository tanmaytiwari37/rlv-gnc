#!/usr/bin/env python
"""
STEP 00: Environment Verification
==================================

What we are checking: Python version, key package versions (numba, cvxpy, clarabel,
numpy, scipy), CPU count, and whether critical environment variables are set.
Also times a Numba JIT warmup to verify compilation works.

Why it matters for landing a rocket: The GNC stack relies on Numba for fast
6-DOF dynamics (500 Hz), CVXPY+Clarabel for convex guidance optimization, and
proper thread control for reproducible Monte Carlo runs. Wrong versions or
missing env vars cause silent performance bugs or non-determinism.

Key equations: N/A (environment check)
"""
from __future__ import annotations
import sys
import os
import platform
import multiprocessing
import numpy as np
import numba
from numba import njit

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes,
    print_env_info, time_numba_jit, LOGS, ROOT
)


@njit(cache=True)
def dummy_jit_func(x: float, y: float) -> float:
    """Simple JIT function for timing."""
    return np.sqrt(x*x + y*y)


@njit(cache=True)
def dynamics_like_jit(pos: np.ndarray, vel: np.ndarray, thrust: float,
                      mass: float, dt: float) -> tuple:
    """Mimics 6-DOF dynamics computation pattern."""
    # Simple gravity + thrust acceleration
    accel = np.array([0.0, 0.0, thrust / mass - 9.80665])
    vel_new = vel + accel * dt
    pos_new = pos + vel_new * dt
    return pos_new, vel_new


def main() -> int:
    print_banner(
        0, "Environment Verification",
        "Check Python, packages, CPU, env vars, and Numba JIT compilation",
        "Wrong versions or missing env vars cause silent performance bugs "
        "or non-deterministic Monte Carlo runs",
        "N/A (environment check)"
    )

    all_passed = True

    # --- Python version ---
    py_version = sys.version_info
    py_ok = py_version.major == 3 and py_version.minor >= 11
    print_result("Python >= 3.11", f"{py_version.major}.{py_version.minor}", "3.11+", tol=0)
    if not py_ok:
        all_passed = False
        print_fail_causes([
            "Project requires Python 3.11+ for typing features and performance",
            "Check .python-version or uv python pin"
        ])

    # --- Package versions ---
    print_env_info()

    # --- CPU count ---
    cpu_count = multiprocessing.cpu_count()
    print_result("CPU cores", cpu_count, ">= 4", tol=0)
    if cpu_count < 4:
        print_warn("CPU cores", f"Only {cpu_count} cores; Monte Carlo will be slow")

    # --- Environment variables ---
    required_vars = {
        "UV_PROJECT_ENVIRONMENT": "Should point outside OneDrive for uv env",
        "NUMBA_CACHE_DIR": "Should point outside OneDrive for Numba cache",
        "OMP_NUM_THREADS": "Should be 1 for reproducible BLAS",
        "OPENBLAS_NUM_THREADS": "Should be 1 for reproducible BLAS",
        "MKL_NUM_THREADS": "Should be 1 for reproducible BLAS",
        "NUMBA_NUM_THREADS": "Should be 1 for Numba parallel determinism",
    }
    for var, desc in required_vars.items():
        val = os.environ.get(var, "NOT SET")
        is_set = val != "NOT SET"
        status = "PASS" if is_set else "WARN"
        print(f"  {status}  {var}: {val} ({desc})")
        if not is_set:
            all_passed = False

    # --- Numba JIT timing ---
    print("\n  Numba JIT timing (after warmup):")
    # Warmup + time simple func
    t1 = time_numba_jit(dummy_jit_func, 3.0, 4.0)
    print(f"    dummy_jit_func: {t1:.2f} us/call")

    # Warmup + time dynamics-like func
    pos = np.array([1000.0, 0.0, -1000.0])
    vel = np.array([-50.0, 0.0, 0.0])
    t2 = time_numba_jit(dynamics_like_jit, pos, vel, 500000.0, 20000.0, 0.002)
    print(f"    dynamics_like_jit: {t2:.2f} us/call")

    # At 500 Hz, we have 2000 us budget per plant step
    budget = 2000.0  # microseconds
    if t2 > budget:
        print_warn("JIT performance", f"dynamics_like_jit ({t2:.1f} us) exceeds 500 Hz budget ({budget} us)")
        all_passed = False
    else:
        print_result("JIT within 500 Hz budget", t2, budget, tol=1.0, unit="us")

    # --- Write summary to log ---
    log_path = LOGS / "step_00_environment.txt"
    # (Output already printed to stdout; run_all.sh will tee to file)

    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Environment ready for GNC simulation")
        return 0
    else:
        print("  OVERALL: FAIL/WARN - See issues above")
        return 1


if __name__ == "__main__":
    sys.exit(main())