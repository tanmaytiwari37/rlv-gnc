#!/usr/bin/env python
"""
Run a single nominal closed-loop 6-DOF landing simulation.

Usage: python scripts/run_nominal.py [--config configs/vehicle.yaml]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.scheduler import (
    run_closed_loop_simulation,
    SchedulerConfig,
)


def main():
    parser = argparse.ArgumentParser(description="Run nominal GNC simulation")
    parser.add_argument("--config", type=str, default="configs/vehicle.yaml",
                        help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--output", type=str, default="runs/nominal_sim.npz",
                        help="Output file for results")
    parser.add_argument("--t-final", type=float, default=None,
                        help="Override final simulation time")
    parser.add_argument("--plot", action="store_true",
                        help="Generate plots after simulation")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        # Try relative to project root
        config_path = Path(__file__).parent.parent / args.config

    full_config = load_config(config_path)
    np.random.seed(args.seed)

    print("=" * 60)
    print("RLV GNC — Nominal Simulation")
    print("=" * 60)
    print(f"Config: {config_path}")
    print(f"Seed: {args.seed}")
    print(f"Vehicle: {full_config.vehicle.mass_wet:.0f} kg wet, {full_config.vehicle.thrust_max/1e3:.0f} kN max thrust")
    print(f"Sim: dt_plant={full_config.sim.dt_plant:.4f}s ({1/full_config.sim.dt_plant:.0f} Hz), "
          f"t_final={full_config.sim.t_final:.0f}s")
    print()

    # Create scheduler config
    scheduler_config = SchedulerConfig(
        dt_plant=full_config.sim.dt_plant,
        dt_nav=full_config.sim.dt_nav,
        dt_control=full_config.sim.dt_control,
        dt_guidance=full_config.sim.dt_guidance,
        t_final=args.t_final if args.t_final else full_config.sim.t_final,
        log_rate=full_config.sim.log_rate,
    )

    # Run simulation
    print("Running closed-loop simulation...")
    log = run_closed_loop_simulation(
        config_path=str(config_path),
        seed=args.seed,
        config=scheduler_config,
    )

    # Print results
    print(f"\nSimulation complete!")
    print(f"  Steps: {log.step}")
    print(f"  Final time: {log.time[-1]:.2f} s")
    print(f"  Final altitude: {log.true_state[-1, 0]:.2f} m")
    print(f"  Final velocity: {np.linalg.norm(log.true_state[-1, 3:6]):.2f} m/s")
    print(f"  Final tilt: {np.degrees(np.arccos(np.clip(log.true_state[-1, 6], -1, 1))):.2f} deg")

    # Touchdown metrics
    final_pos = log.true_state[-1, 0:3]
    final_vel = log.true_state[-1, 3:6]
    final_quat = log.true_state[-1, 6:10]

    # Tilt angle from vertical
    from rlv_gnc.core.quaternion import quat_to_dcm
    C_IB = quat_to_dcm(final_quat)
    x_body_I = C_IB[:, 0]
    cos_tilt = x_body_I[0]
    tilt_deg = np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0)))

    print(f"\nTouchdown metrics:")
    print(f"  Position (UEN): [{final_pos[0]:.2f}, {final_pos[1]:.2f}, {final_pos[2]:.2f}] m")
    print(f"  Velocity: [{final_vel[0]:.2f}, {final_vel[1]:.2f}, {final_vel[2]:.2f}] m/s")
    print(f"  Speed: {np.linalg.norm(final_vel):.2f} m/s")
    print(f"  Tilt from vertical: {tilt_deg:.2f} deg")
    print(f"  Downrange error: {np.sqrt(final_pos[1]**2 + final_pos[2]**2):.2f} m")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        time=log.time,
        true_state=log.true_state,
        nav_state=log.nav_state,
        thrust_cmd=log.thrust_cmd,
        gimbal_cmd=log.gimbal_cmd,
        thrust_actual=log.thrust_actual,
        gimbal_actual=log.gimbal_actual,
        ref_position=log.ref_position,
        ref_velocity=log.ref_velocity,
        ref_quaternion=log.ref_quaternion,
        ref_thrust=log.ref_thrust,
        replan_times=np.array(log.replan_times),
        replan_success=np.array(log.replan_success, dtype=bool),
    )
    print(f"\nResults saved to: {output_path}")

    # Plot if requested
    if args.plot:
        try:
            from scripts.plot_results import plot_simulation
            plot_simulation(log, output_path.with_suffix('.html'))
        except ImportError:
            print("Plotting not available (install plotly)")

    return 0


if __name__ == "__main__":
    sys.exit(main())