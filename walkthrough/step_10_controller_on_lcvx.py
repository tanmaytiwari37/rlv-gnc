#!/usr/bin/env python
"""
STEP 10 (Phase 2): Controller on LCvX 3-DOF Trajectory (Closed Loop, True State)

Closed-loop 6-DOF simulation tracking LCvX 3-DOF reference.
Outer loop PD with bandwidth-derived gains (omega_outer=0.2, zeta_outer=0.8).
No filters, no reference governor.
"""
from __future__ import annotations
import sys
import os

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation import simulate_landing, print_1hz_table, print_detailed_log


def main() -> int:
    # Load config
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml"))

    # Run simulation using the unified function
    print("\nRunning closed-loop simulation via simulate_landing()...")
    result = simulate_landing(cfg, seed=None, log_detail=True)

    # Print LCvX info
    print(f"LCvX status: {result.lcvx_status}, tf={result.lcvx_tf:.1f}s, fuel={result.lcvx_fuel:.1f}kg")

    # Print detailed control-step log for diagnostic window
    if result.detailed_log:
        print_detailed_log(result.detailed_log)

    # Print 1 Hz table
    print_1hz_table(result.table)

    # Touchdown metrics
    print("-"*130)
    print(f"\nTouchdown: speed={np.linalg.norm([result.v_vert, result.v_horiz]):.2f} m/s  horiz_err={result.horiz_err:.2f} m  tilt={result.tilt:.2f} deg")
    print(f"PASS" if result.passed else "FAIL")
    return 0 if result.passed else 1


if __name__ == "__main__":
    import numpy as np
    sys.exit(main())