#!/usr/bin/env python
"""
Run a single nominal closed-loop 6-DOF landing simulation.

Usage: python scripts/run_nominal.py [--config configs/vehicle.yaml]
"""
import argparse
from pathlib import Path

import numpy as np

from rlv_gnc.core.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Run nominal GNC simulation")
    parser.add_argument("--config", type=str, default="configs/vehicle.yaml",
                        help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        # Try relative to project root
        config_path = Path(__file__).parent.parent / args.config

    config = load_config(config_path)
    np.random.default_rng(args.seed)

    print("=" * 60)
    print("RLV GNC — Nominal Simulation")
    print("=" * 60)
    print(f"Config: {config_path}")
    print(f"Seed: {args.seed}")
    print(f"Vehicle: {config.vehicle.mass_wet:.0f} kg wet, {config.vehicle.thrust_max/1e3:.0f} kN max thrust")
    print(f"Sim: dt_plant={config.sim.dt_plant:.4f}s ({1/config.sim.dt_plant:.0f} Hz), "
          f"t_final={config.sim.t_final:.0f}s")
    print()

    # TODO: Implement full GNC loop
    # 1. Load initial state
    # 2. Run multi-rate scheduler
    # 3. At each step:
    #    - Plant (500 Hz)
    #    - Sensors + MEKF (100 Hz)
    #    - Control (50 Hz)
    #    - Guidance (0.5 Hz replan)
    # 4. Log results
    # 5. Plot

    print("TODO: Implement full GNC loop (Day 8 milestone)")
    print("Steps needed:")
    print("  1. Dynamics + environment + actuators (Day 2)")
    print("  2. 3-DOF LCvx + 6-DOF SCvx (Days 3-5)")
    print("  3. TV-LQR control (Day 6)")
    print("  4. MEKF navigation (Day 7)")
    print("  5. Multi-rate scheduler integration (Day 8)")


if __name__ == "__main__":
    main()