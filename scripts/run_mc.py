#!/usr/bin/env python
"""
Monte Carlo script for RLV GNC with MEKF navigation.

Runs N cases with physical dispersions (initial state, mass, body rate, density, wind,
thrust, Isp, inertia) AND seeded sensor noise. One seed controls both.

Uses ProcessPoolExecutor with max_workers=5. Appends results to runs/mc_mekf_<N>.jsonl
as they finish. On restart, skips seeds already in the file.

Per-run metrics saved:
- seed, passed, v_vert, v_horiz, speed, horiz_err, tilt, max_gimbal, fuel_used,
  contact_time, touchdown nav errors (pos, vel, tilt) and their 1-sigma,
  mean NEES over t>=5 s, wall time
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


from rlv_gnc.core.config import load_config
from rlv_gnc.core.quaternion import quat_mul
from rlv_gnc.simulation.landing_sim import SimulationResult, simulate_landing

# Dispersion definitions matching step_10b_dispersions.py (1-sigma values)
DISPERSIONS = {
    "pos_std": 10.0,           # m
    "vel_std": 1.0,            # m/s
    "att_std_deg": 1.0,        # deg
    "mass_std_kg": 50.0,       # kg
    "omega_std_deg_s": 0.5,    # deg/s
    "rho_rel_std": 0.1,        # 10% density variation
    "wind_std": 2.0,           # m/s wind
    "thrust_rel_std": 0.02,    # 2% thrust variation
    "isp_rel_std": 0.01,       # 1% Isp variation
    "inertia_rel_std": 0.05,   # 5% inertia variation
}


def load_existing_results(output_file: Path) -> dict[int, dict]:
    """Load already-completed seeds from JSONL file."""
    completed = {}
    if output_file.exists():
        with open(output_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        result = json.loads(line)
                        completed[result["seed"]] = result
                    except json.JSONDecodeError:
                        pass
    return completed


def run_single_mc(
    seed: int,
    config_path: str | None = None,
    return_full_result: bool = False,
    replan_period: float | None = None,
    t_go: float = 42.0,
) -> dict[str, Any] | SimulationResult:
    """
    Run a single Monte Carlo case with given seed.

    The seed controls BOTH physical dispersions AND sensor noise.
    Returns a dictionary with all metrics, or the full SimulationResult if
    return_full_result=True.
    """
    start_time = time.perf_counter()

    # Load config
    if config_path:
        cfg = load_config(config_path)
    else:
        cfg = load_config()

    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim
    guidance_cfg = cfg.guidance
    sensor_cfg = cfg.sensors

    # Set the master seed for this run
    np.random.seed(seed)

    # --- Apply dispersions to initial state ---
    pos_disp = np.random.normal(0, DISPERSIONS["pos_std"], 3)
    vel_disp = np.random.normal(0, DISPERSIONS["vel_std"], 3)
    att_disp_deg = np.random.normal(0, DISPERSIONS["att_std_deg"], 3)
    mass_disp = np.random.normal(0, DISPERSIONS["mass_std_kg"])
    omega_disp_deg = np.random.normal(0, DISPERSIONS["omega_std_deg_s"], 3)

    # Solve LCvX to get reference trajectory for initial attitude
    from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
    from rlv_gnc.guidance.trajectory import Trajectory

    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=100, max_iters=guidance_cfg.max_iters_cold,
        trust_region_initial=guidance_cfg.trust_region_initial,
        trust_region_min=guidance_cfg.trust_region_min,
        virtual_control_weight=guidance_cfg.virtual_control_weight,
        glide_slope_angle_deg=guidance_cfg.glide_slope_angle_deg,
        max_tilt_deg=guidance_cfg.max_tilt_deg,
        max_omega_deg_s=guidance_cfg.max_omega_deg_s,
        solver="CLARABEL", verbose=False
    )

    r0_nom = np.array([sim_cfg.init_altitude, 0.0, sim_cfg.init_downrange])
    v0_nom = np.array(sim_cfg.init_velocity)
    m0_nom = vehicle.mass_wet
    # Gate target: 10m altitude, -0.75 m/s descent rate (UEN: x=Up)
    r_tgt = np.array([10.0, 0.0, 0.0])
    v_tgt = np.array([-0.75, 0.0, 0.0])

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    lcvx_res = lcvx.solve(r0_nom, v0_nom, m0_nom, r_tgt, v_tgt, t_go)

    if not lcvx_res.get("success", False):
        return {
            "seed": seed,
            "passed": False,
            "wall_time": time.perf_counter() - start_time,
            "error": "LCvX failed"
        }

    ref = Trajectory.from_lcvx_solution(lcvx_res)
    rp0 = ref.interpolate(0.0)
    init_q = rp0.q_IB
    init_pitch = np.degrees(2.0 * init_q[2])
    init_yaw = np.degrees(2.0 * init_q[1])

    # Build initial state with dispersions
    init_alt = sim_cfg.init_altitude + pos_disp[0]
    init_downrange = sim_cfg.init_downrange + pos_disp[2]
    init_vel = np.array(sim_cfg.init_velocity) + vel_disp
    init_pitch_disp = init_pitch + att_disp_deg[1]
    init_yaw_disp = init_yaw + att_disp_deg[2]
    init_roll_disp = att_disp_deg[0]
    init_mass = vehicle.mass_wet + mass_disp
    init_omega = np.radians(omega_disp_deg)

    from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state
    x0 = make_initial_state(init_alt, init_downrange, init_vel,
                           (init_roll_disp, init_pitch_disp, init_yaw_disp), init_omega, init_mass)

    # Atmosphere dispersions
    rho_scale = 1.0 + np.random.normal(0, DISPERSIONS["rho_rel_std"])
    wind_scale = np.random.normal(0, DISPERSIONS["wind_std"], 3)
    atmosphere_dispersions = {"rho_rel_std": DISPERSIONS["rho_rel_std"], "wind_std": DISPERSIONS["wind_std"]}

    # Vehicle parameter dispersions
    thrust_scale = 1.0 + np.random.normal(0, DISPERSIONS["thrust_rel_std"])
    isp_scale = 1.0 + np.random.normal(0, DISPERSIONS["isp_rel_std"])
    inertia_scale = 1.0 + np.random.normal(0, DISPERSIONS["inertia_rel_std"])
    vehicle_dispersions = {
        "thrust_rel_std": DISPERSIONS["thrust_rel_std"],
        "isp_rel_std": DISPERSIONS["isp_rel_std"],
        "inertia_rel_std": DISPERSIONS["inertia_rel_std"]
    }

    # --- Run simulation with MEKF navigation ---
    # Pass the seed to simulate_landing which will use it for sensor noise
    result = simulate_landing(
        cfg,
        x0=x0,
        seed=seed,
        log_detail=False,
        truth_log=True,
        truth_log_hz=100.0,
        atmosphere_dispersions=atmosphere_dispersions,
        vehicle_dispersions=vehicle_dispersions,
        nav="mekf",
        replan_period=replan_period,
        t_go=t_go,
        verbose=False  # Silence config prints in workers
    )

    wall_time = time.perf_counter() - start_time

    # Compute touchdown navigation errors and NEES from nav_log
    nav_pos_err = 0.0
    nav_vel_err = 0.0
    nav_tilt_err = 0.0
    nav_pos_1sigma = 0.0
    nav_vel_1sigma = 0.0
    nav_tilt_1sigma = 0.0
    mean_nees = 0.0

    if result.nav_log is not None and len(result.nav_log['t']) > 0:
        t_nav = result.nav_log['t']
        r_true = result.nav_log['r_true']
        v_true = result.nav_log['v_true']
        q_true = result.nav_log['q_true']
        r_est = result.nav_log['r_est']
        v_est = result.nav_log['v_est']
        q_est = result.nav_log['q_est']
        P_diag = result.nav_log['P_diag']

        # Touchdown nav errors (last entry)
        if len(r_true) > 0:
            idx = -1
            dr = r_true[idx] - r_est[idx]
            dv = v_true[idx] - v_est[idx]
            nav_pos_err = np.linalg.norm(dr)
            nav_vel_err = np.linalg.norm(dv)

            # Attitude error at touchdown
            qe = q_est[idx]
            qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
            dqe = quat_mul(qe_conj, q_true[idx])
            if dqe[0] < 0:
                dqe = -dqe
            dtheta = 2.0 * dqe[1:]
            nav_tilt_err = np.degrees(np.linalg.norm(dtheta))

            # 1-sigma from covariance at touchdown
            P_final = np.diag(P_diag[idx])
            nav_pos_1sigma = float(np.sqrt(P_final[0, 0] + P_final[1, 1] + P_final[2, 2]))
            nav_vel_1sigma = float(np.sqrt(P_final[3, 3] + P_final[4, 4] + P_final[5, 5]))
            # Attitude 1-sigma (tilt = sqrt(var_y + var_z))
            nav_tilt_1sigma = float(np.degrees(np.sqrt(P_final[7, 7] + P_final[8, 8])))

        # Mean NEES over t >= 5s
        if len(t_nav) > 0:
            mask = t_nav >= 5.0
            if np.any(mask):
                nees_vals = []
                for i in np.where(mask)[0]:
                    dr = r_true[i] - r_est[i]
                    dv = v_true[i] - v_est[i]
                    qe = q_est[i]
                    qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
                    dqe = quat_mul(qe_conj, q_true[i])
                    if dqe[0] < 0:
                        dqe = -dqe
                    dtheta = 2.0 * dqe[1:]

                    P = np.diag(P_diag[i])
                    try:
                        dx = np.zeros(15)
                        dx[0:3] = dr
                        dx[3:6] = dv
                        dx[6:9] = dtheta
                        # bias errors not available in nav_log, skip those blocks
                        # Just compute NEES for pos/vel/att (9 dof)
                        nees = dr @ np.linalg.inv(P[0:3, 0:3]) @ dr \
                               + dv @ np.linalg.inv(P[3:6, 3:6]) @ dv \
                               + dtheta @ np.linalg.inv(P[6:9, 6:9]) @ dtheta
                        nees_vals.append(nees)
                    except np.linalg.LinAlgError:
                        pass

                if nees_vals:
                    mean_nees = np.mean(nees_vals)

    # Flown fuel = initial mass - touchdown mass (from truth log)
    flown_fuel = 0.0
    if result.truth_log is not None and 'mass' in result.truth_log and len(result.truth_log['mass']) > 0:
        m0 = result.truth_log['mass'][0]
        m_td = result.truth_log['mass'][-1]
        flown_fuel = m0 - m_td

    def to_python(val):
        """Convert numpy types to Python native types for JSON serialization."""
        if isinstance(val, (np.bool_, np.integer, np.floating)):
            return val.item()
        return val

    # Dispersion draws (read-only exposure for diagnostics, e.g. T20 seed-95 diagnosis)
    dr0 = float(np.linalg.norm(pos_disp))
    dv0 = float(np.linalg.norm(vel_disp))
    att0 = float(np.linalg.norm(att_disp_deg))
    omega0 = float(np.linalg.norm(omega_disp_deg))
    dispersions = {
        "dr0": dr0, "dv0": dv0, "att0_deg": att0, "omega0_deg_s": omega0,
        "pos_disp": pos_disp.tolist(), "vel_disp": vel_disp.tolist(),
        "att_disp_deg": att_disp_deg.tolist(), "mass_disp_kg": float(mass_disp),
        "omega_disp_deg_s": omega_disp_deg.tolist(),
        "rho_scale": float(rho_scale), "wind_scale": wind_scale.tolist(),
        "thrust_scale": float(thrust_scale), "isp_scale": float(isp_scale),
        "inertia_scale": float(inertia_scale),
    }

    metrics = {
        "seed": to_python(seed),
        "passed": to_python(result.passed),
        "v_vert": to_python(result.v_vert),
        "v_horiz": to_python(result.v_horiz),
        "speed": to_python(np.sqrt(result.v_vert**2 + result.v_horiz**2)),
        "horiz_err": to_python(result.horiz_err),
        "tilt": to_python(result.tilt),
        "max_gimbal": to_python(result.max_gimbal),
        "fuel_planned": to_python(result.lcvx_fuel),
        "fuel_used": to_python(flown_fuel),  # Flown fuel = m0 - m_touchdown
        "contact_time": to_python(result.contact_time),
        "nav_pos_err": to_python(nav_pos_err),
        "nav_vel_err": to_python(nav_vel_err),
        "nav_tilt_err": to_python(nav_tilt_err),
        "nav_pos_1sigma": to_python(nav_pos_1sigma),
        "nav_vel_1sigma": to_python(nav_vel_1sigma),
        "nav_tilt_1sigma": to_python(nav_tilt_1sigma),
        "mean_nees": to_python(mean_nees),
        "replans": to_python(result.replan_count),
        "replan_fails": to_python(result.replan_failures),
        "max_solve_s": to_python(result.replan_max_solve_time),
        "wall_time": to_python(wall_time),
        "lcvx_status": result.lcvx_status,
        "lcvx_tf": to_python(result.lcvx_tf),
        "dispersions": dispersions,
    }

    if return_full_result:
        return result
    return metrics


def print_summary(results: list[dict], n_total: int):
    """Print final Monte Carlo summary statistics."""
    if not results:
        print("No results to summarize.")
        return

    passed = [r for r in results if r.get("passed", False)]
    failed = [r for r in results if not r.get("passed", False)]
    n_pass = len(passed)
    n_total_ran = len(results)

    print("\n" + "=" * 80)
    print(f"MONTE CARLO SUMMARY ({n_pass}/{n_total_ran} passed, {100*n_pass/n_total_ran:.1f}%)")
    print("=" * 80)

    # Metrics to summarize
    metrics = {
        "speed": "Landing Speed (m/s)",
        "horiz_err": "Horizontal Error (m)",
        "tilt": "Max Tilt (deg)",
        "max_gimbal": "Max Gimbal (deg)",
        "fuel_used": "Flown Fuel (kg)",
        "fuel_planned": "Planned Fuel (kg)",
    }

    for key, label in metrics.items():
        vals = np.array([r[key] for r in results if key in r])
        if len(vals) == 0:
            continue
        print(f"\n{label}:")
        print(f"  Mean:   {np.mean(vals):.3f}")
        print(f"  Std:    {np.std(vals):.3f}")
        print(f"  Min:    {np.min(vals):.3f}")
        print(f"  Max:    {np.max(vals):.3f}")
        print(f"  Median: {np.median(vals):.3f}")
        print(f"  95%ile: {np.percentile(vals, 95):.3f}")

    # Mean NEES
    nees_vals = [r.get("mean_nees", 0) for r in results if "mean_nees" in r and r["mean_nees"] > 0]
    if nees_vals:
        print("\nMean NEES (t>=5s, 9 dof):")
        print(f"  Mean:   {np.mean(nees_vals):.3f}")
        print(f"  Std:    {np.std(nees_vals):.3f}")
        print(f"  Min:    {np.min(nees_vals):.3f}")
        print(f"  Max:    {np.max(nees_vals):.3f}")

    # Failed seeds
    if failed:
        print(f"\nFAILED SEEDS ({len(failed)}):")
        for r in failed:
            speed = r.get('speed', 'N/A')
            horiz_err = r.get('horiz_err', 'N/A')
            tilt = r.get('tilt', 'N/A')
            max_gimbal = r.get('max_gimbal', 'N/A')
            fuel = r.get('fuel_used', 'N/A')
            mean_nees = r.get('mean_nees', 'N/A')
            def fmt(val, fmt_str):
                try:
                    return fmt_str.format(val)
                except (ValueError, TypeError):
                    return str(val)
            fuel_used = r.get('fuel_used', 'N/A')
            fuel_planned = r.get('fuel_planned', 'N/A')
            print(f"  seed={r['seed']}: passed={r['passed']}, "
                  f"speed={fmt(speed, '{:.2f}')}, "
                  f"horiz_err={fmt(horiz_err, '{:.2f}')}, "
                  f"tilt={fmt(tilt, '{:.2f}')}, "
                  f"max_gimbal={fmt(max_gimbal, '{:.2f}')}, "
                  f"fuel_flown={fmt(fuel_used, '{:.1f}')}, "
                  f"fuel_planned={fmt(fuel_planned, '{:.1f}')}, "
                  f"mean_nees={fmt(mean_nees, '{:.2f}')}")
            if "error" in r:
                print(f"    Error: {r['error']}")

    # Wall time stats
    wall_times = [r.get("wall_time", 0) for r in results if "wall_time" in r]
    if wall_times:
        print("\nWall time per run:")
        print(f"  Mean:   {np.mean(wall_times):.1f} s")
        print(f"  Std:    {np.std(wall_times):.1f} s")
        print(f"  Min:    {np.min(wall_times):.1f} s")
        print(f"  Max:    {np.max(wall_times):.1f} s")
        total_time = sum(wall_times)
        print(f"  Total (sequential): {total_time:.1f} s")
        print(f"  Estimate for N=100 (5 workers): {total_time / len(wall_times) * 100 / 5:.1f} s")


def main():
    parser = argparse.ArgumentParser(description="Run Monte Carlo simulation with MEKF navigation")
    parser.add_argument("-n", "--num-runs", type=int, default=100,
                        help="Number of Monte Carlo runs (default: 100)")
    parser.add_argument("--max-workers", type=int, default=5,
                        help="Number of parallel workers (default: 5)")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to vehicle config YAML (default: use built-in)")
    parser.add_argument("--output-dir", type=str, default="runs",
                        help="Output directory for results (default: runs)")
    parser.add_argument("--output", type=str, default=None,
                        help="Explicit output JSONL file path (overrides default mc_mekf_<N>[_replan<P>].jsonl)")
    parser.add_argument("--replan-period", type=float, default=None,
                        help="LCvx re-plan period [s] from the MEKF estimate (None = disabled, current behaviour)")
    parser.add_argument("--t-go", type=float, default=42.0,
                        help="LCvX time-to-go for the initial solve [s] (default: 42.0)")
    args = parser.parse_args()

    n_runs = args.num_runs
    max_workers = args.max_workers
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    if args.output is not None:
        output_file = Path(args.output)
        output_file.parent.mkdir(parents=True, exist_ok=True)
    elif args.replan_period is not None:
        output_file = output_dir / f"mc_mekf_{n_runs}_replan{args.replan_period}.jsonl"
    else:
        output_file = output_dir / f"mc_mekf_{n_runs}.jsonl"

    # Load already completed seeds
    completed = load_existing_results(output_file)
    print(f"Found {len(completed)} already-completed seeds in {output_file}")

    # Determine which seeds to run
    all_seeds = list(range(n_runs))
    seeds_to_run = [s for s in all_seeds if s not in completed]

    if not seeds_to_run:
        print("All seeds already completed. Nothing to do.")
        # Still print summary from existing results
        results = list(completed.values())
        results.sort(key=lambda r: r["seed"])
        print_summary(results, n_runs)
        return 0

    print(f"Running {len(seeds_to_run)} seeds (0 to {n_runs-1}, skipping completed)...")
    print(f"Using ProcessPoolExecutor(max_workers={max_workers})")
    print(f"Results will be appended to {output_file}")
    print("=" * 80)

    config_path = args.config

    # Run in parallel
    results = list(completed.values())

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_seed = {
            executor.submit(run_single_mc, seed, config_path,
                            replan_period=args.replan_period,
                            t_go=args.t_go): seed
            for seed in seeds_to_run
        }

        for future in as_completed(future_to_seed):
            seed = future_to_seed[future]
            try:
                result = future.result()

                # Append to JSONL file immediately
                with open(output_file, "a") as f:
                    f.write(json.dumps(result) + "\n")

                # Only add to results after successful write
                results.append(result)

                # Print progress
                status = "PASS" if result.get("passed", False) else "FAIL"
                wall = result.get("wall_time", 0)
                print(f"seed={seed:3d}  {status}  "
                      f"speed={result.get('speed', 0):.2f}  "
                      f"horiz_err={result.get('horiz_err', 0):.2f}  "
                      f"tilt={result.get('tilt', 0):.2f}  "
                      f"wall={wall:.1f}s")

            except Exception as e:
                print(f"seed={seed:3d}  ERROR: {e}")
                error_result = {
                    "seed": seed,
                    "passed": False,
                    "wall_time": 0.0,
                    "error": str(e)
                }
                results.append(error_result)
                with open(output_file, "a") as f:
                    f.write(json.dumps(error_result) + "\n")

    # Sort results by seed for consistent output
    results.sort(key=lambda r: r["seed"])

    # Print final summary
    print_summary(results, n_runs)

    # Return exit code based on pass rate
    n_passed = sum(1 for r in results if r.get("passed", False))
    return 0 if n_passed > len(results) / 2 else 1


if __name__ == "__main__":
    sys.exit(main())