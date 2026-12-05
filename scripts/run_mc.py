#!/usr/bin/env python
"""
Run Monte Carlo simulations for the RLV GNC simulator.

Usage: python scripts/run_mc.py [--runs 200] [--workers 5] [--config configs/vehicle.yaml]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import h5py

# Thread hygiene: set BEFORE importing numpy in workers
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(k, "1")


def _init_worker():
    """Worker initializer: warm up Numba JIT cache."""
    # Numba functions are already compiled with cache=True
    pass


def run_single_mc(args_tuple) -> dict:
    """
    Run a single Monte Carlo simulation.

    Args:
        args_tuple: (seed, config_dict, t_final)

    Returns:
        Summary dict with key metrics
    """
    seed, config_dict, t_final = args_tuple

    # Reconstruct config objects from dict
    from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, SensorConfig
    from rlv_gnc.core.config import GuidanceConfig, ControlConfig, SimConfig, Config

    vehicle = VehicleConfig(**config_dict.get("vehicle", {}))
    environment = EnvironmentConfig(**config_dict.get("environment", {}))
    sensors = SensorConfig(**config_dict.get("sensors", {}))
    guidance = GuidanceConfig(**config_dict.get("guidance", {}))
    control = ControlConfig(**config_dict.get("control", {}))
    sim = SimConfig(**config_dict.get("sim", {}))

    config = Config(vehicle, environment, sensors, guidance, control, sim)

    # Override sim t_final if provided
    if t_final is not None:
        sim.t_final = t_final

    np.random.seed(seed)

    # Run simulation
    from rlv_gnc.simulation.scheduler import run_closed_loop_simulation, SchedulerConfig

    scheduler_config = SchedulerConfig(
        dt_plant=sim.dt_plant,
        dt_nav=sim.dt_nav,
        dt_control=sim.dt_control,
        dt_guidance=sim.dt_guidance,
        t_final=sim.t_final,
        log_rate=sim.log_rate,
    )

    # Need to run without the convenience function to use our config
    from rlv_gnc.simulation.scheduler import MultiRateScheduler, SimulationLog

    scheduler = MultiRateScheduler(
        scheduler_config,
        vehicle, environment, guidance, control, sensors, sim
    )
    scheduler.initialize()

    max_steps = int(sim.t_final / sim.dt_plant) + 100
    log = SimulationLog(max_steps)
    log = scheduler.run(log)

    # Extract touchdown metrics
    final_state = log.true_state[-1]
    final_pos = final_state[0:3]
    final_vel = final_state[3:6]
    final_quat = final_state[6:10]

    # Tilt angle
    from rlv_gnc.core.quaternion import quat_to_dcm
    C_IB = quat_to_dcm(final_quat)
    x_body_I = C_IB[:, 0]
    cos_tilt = x_body_I[0]
    tilt_deg = float(np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0))))

    # Fuel used
    fuel_used = vehicle.mass_wet - final_state[14] if len(final_state) > 14 else 0.0

    # Check if all replans succeeded
    replan_success = all(log.replan_success) if log.replan_success else False

    return {
        "seed": seed,
        "touchdown_pos": final_pos.tolist(),
        "touchdown_vel": final_vel.tolist(),
        "touchdown_tilt_deg": tilt_deg,
        "fuel_used_kg": float(fuel_used),
        "solver_success": replan_success,
        "wall_time_s": 0.0,  # Could add timing
        "final_time": float(log.time[-1]),
        "final_altitude": float(final_pos[0]),
        "downrange_error": float(np.sqrt(final_pos[1]**2 + final_pos[2]**2)),
        "speed": float(np.linalg.norm(final_vel)),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Monte Carlo simulations")
    parser.add_argument("--runs", type=int, default=200, help="Number of MC runs")
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel workers")
    parser.add_argument("--config", type=str, default="configs/vehicle.yaml",
                        help="Path to config YAML")
    parser.add_argument("--output", type=str, default="runs/mc_results.h5",
                        help="Output HDF5 file")
    parser.add_argument("--t-final", type=float, default=None,
                        help="Override final simulation time")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        config_path = Path(__file__).parent.parent / args.config

    # Load config as dict for pickling
    import yaml
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("RLV GNC — Monte Carlo")
    print("=" * 60)
    print(f"Runs: {args.runs}")
    print(f"Workers: {args.workers}")
    print(f"Output: {output_path}")
    print(f"Config: {config_path}")
    print()

    # Run Monte Carlo
    seeds = list(range(args.runs))
    task_args = [(seed, config_dict, args.t_final) for seed in seeds]

    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as executor:
        futures = {executor.submit(run_single_mc, arg): arg[0] for arg in task_args}

        for i, future in enumerate(as_completed(futures)):
            result = future.result()
            results.append(result)
            if (i + 1) % 10 == 0 or (i + 1) == args.runs:
                print(f"Completed {i + 1}/{args.runs} runs...")

    # Sort by seed
    results.sort(key=lambda x: x["seed"])

    # Save to HDF5
    with h5py.File(output_path, "w") as f:
        # Scalar results
        grp_scalar = f.create_group("scalar")
        n = len(results)
        grp_scalar.create_dataset("seed", data=np.array([r["seed"] for r in results]))
        grp_scalar.create_dataset("touchdown_pos", data=np.array([r["touchdown_pos"] for r in results]))
        grp_scalar.create_dataset("touchdown_vel", data=np.array([r["touchdown_vel"] for r in results]))
        grp_scalar.create_dataset("touchdown_tilt_deg", data=np.array([r["touchdown_tilt_deg"] for r in results]))
        grp_scalar.create_dataset("fuel_used_kg", data=np.array([r["fuel_used_kg"] for r in results]))
        grp_scalar.create_dataset("solver_success", data=np.array([r["solver_success"] for r in results]))
        grp_scalar.create_dataset("final_time", data=np.array([r["final_time"] for r in results]))
        grp_scalar.create_dataset("final_altitude", data=np.array([r["final_altitude"] for r in results]))
        grp_scalar.create_dataset("downrange_error", data=np.array([r["downrange_error"] for r in results]))
        grp_scalar.create_dataset("speed", data=np.array([r["speed"] for r in results]))

    # Compute statistics
    tilt = np.array([r["touchdown_tilt_deg"] for r in results])
    downrange = np.array([r["downrange_error"] for r in results])
    speed = np.array([r["speed"] for r in results])
    fuel = np.array([r["fuel_used_kg"] for r in results])
    success = np.array([r["solver_success"] for r in results])

    print(f"\nMonte Carlo complete: {len(results)} runs")
    print(f"\nStatistics:")
    print(f"  Solver success rate: {100*np.mean(success):.1f}%")
    print(f"  Tilt (deg): mean={np.mean(tilt):.2f}, std={np.std(tilt):.2f}, max={np.max(tilt):.2f}")
    print(f"  Downrange error (m): mean={np.mean(downrange):.2f}, std={np.std(downrange):.2f}, max={np.max(downrange):.2f}")
    print(f"  Touchdown speed (m/s): mean={np.mean(speed):.2f}, std={np.std(speed):.2f}, max={np.max(speed):.2f}")
    print(f"  Fuel used (kg): mean={np.mean(fuel):.1f}, std={np.std(fuel):.1f}")

    # Percentiles
    print(f"\nPercentiles:")
    for p in [50, 90, 95, 99]:
        print(f"  Tilt {p}th: {np.percentile(tilt, p):.2f} deg")
        print(f"  Downrange {p}th: {np.percentile(downrange, p):.2f} m")
        print(f"  Speed {p}th: {np.percentile(speed, p):.2f} m/s")

    print(f"\nResults saved to: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())