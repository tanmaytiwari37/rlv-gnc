#!/usr/bin/env python
"""
Run Monte Carlo simulations for the RLV GNC simulator.

Usage: python scripts/run_mc.py [--runs 200] [--workers 5] [--config configs/vehicle.yaml]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Thread hygiene: set BEFORE importing numpy in workers
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(k, "1")


def _init_worker():
    """Worker initializer: warm up Numba JIT cache."""
    # Numba functions are already compiled with cache=True
    # Just ensure they're loaded


def run_single_mc(seed: int, config_dict: dict) -> dict:
    """
    Run a single Monte Carlo simulation.

    Returns summary dict with key metrics.
    """
    # TODO: Implement full MC run
    # 1. Sample dispersions
    # 2. Run closed-loop sim
    # 3. Return touchdown metrics

    np.random.default_rng(seed)

    # Placeholder results
    return {
        "seed": seed,
        "touchdown_pos": [0.0, 0.0],
        "touchdown_vel": [0.0, 0.0, 0.0],
        "touchdown_tilt_deg": 0.0,
        "fuel_used_kg": 0.0,
        "solver_success": True,
        "wall_time_s": 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Monte Carlo simulations")
    parser.add_argument("--runs", type=int, default=200, help="Number of MC runs")
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel workers")
    parser.add_argument("--config", type=str, default="configs/vehicle.yaml",
                        help="Path to config YAML")
    parser.add_argument("--output", type=str, default="runs/mc_results.h5",
                        help="Output HDF5 file")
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
    print()

    # Run Monte Carlo
    seeds = list(range(args.runs))

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as executor:
        futures = [executor.submit(run_single_mc, seed, config_dict) for seed in seeds]

        results = []
        for i, future in enumerate(futures):
            result = future.result()
            results.append(result)
            if (i + 1) % 10 == 0:
                print(f"Completed {i + 1}/{args.runs} runs...")

    # TODO: Save to HDF5/Parquet, compute statistics, plot

    print(f"\nMonte Carlo complete: {len(results)} runs")
    print("TODO: Save results, compute statistics, generate plots (Day 9)")


if __name__ == "__main__":
    main()