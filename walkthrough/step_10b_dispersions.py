#!/usr/bin/env python
"""
STEP 10b: Dispersion Analysis - Monte Carlo Simulation

Run 30 Monte Carlo cases with dispersions on:
- Initial state (position, velocity, attitude, mass)
- Atmosphere (density, wind)
- Vehicle parameters (mass, inertia, Isp, thrust)
- Sensor noise (simulated via initial state errors)

Statistics collected: landing speed, horizontal error, tilt angle, fuel used
"""

from __future__ import annotations
import sys
import numpy as np
from typing import List, Dict
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation import simulate_landing, SimulationResult


def run_single_monte_carlo(cfg, dispersions: Dict, seed: int) -> Dict:
    """Run a single Monte Carlo simulation with given dispersions."""
    np.random.seed(seed)

    # --- Apply dispersions to initial state ---
    # Position dispersions (m)
    pos_disp = np.random.normal(0, dispersions["pos_std"], 3)
    # Velocity dispersions (m/s)
    vel_disp = np.random.normal(0, dispersions["vel_std"], 3)
    # Attitude dispersions (deg)
    att_disp_deg = np.random.normal(0, dispersions["att_std_deg"], 3)
    # Mass dispersion (kg)
    mass_disp = np.random.normal(0, dispersions["mass_std_kg"])
    # Initial angular rate dispersion (deg/s)
    omega_disp_deg = np.random.normal(0, dispersions["omega_std_deg_s"], 3)

    # We need to compute the nominal initial quaternion from reference to add attitude dispersions
    # First, solve LCvX to get reference trajectory
    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim
    guidance_cfg = cfg.guidance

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
    r_tgt = np.zeros(3); v_tgt = np.zeros(3)
    t_go = 42.0

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    lcvx_res = lcvx.solve(r0_nom, v0_nom, m0_nom, r_tgt, v_tgt, t_go)

    if not lcvx_res.get("success", False):
        return {"success": False, "reason": "LCvX failed"}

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
    init_roll_disp = att_disp_deg[0]  # roll dispersion
    init_mass = vehicle.mass_wet + mass_disp
    init_omega = np.radians(omega_disp_deg)

    from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state
    x0 = make_initial_state(init_alt, init_downrange, init_vel,
                           (init_roll_disp, init_pitch_disp, init_yaw_disp), init_omega, init_mass)

    # Atmosphere dispersions
    rho_scale = 1.0 + np.random.normal(0, dispersions["rho_rel_std"])
    wind_scale = np.random.normal(0, dispersions["wind_std"], 3)
    atmosphere_dispersions = {"rho_rel_std": 0.0, "wind_std": 0.0}
    # We'll pass the actual scales as keyword args

    # Vehicle parameter dispersions
    thrust_scale = 1.0 + np.random.normal(0, dispersions["thrust_rel_std"])
    isp_scale = 1.0 + np.random.normal(0, dispersions["isp_rel_std"])
    inertia_scale = 1.0 + np.random.normal(0, dispersions["inertia_rel_std"])
    vehicle_dispersions = {"thrust_rel_std": 0.0, "isp_rel_std": 0.0, "inertia_rel_std": 0.0}

    # Run simulation
    result = simulate_landing(
        cfg,
        x0=x0,
        seed=seed,
        log_detail=False,
        atmosphere_dispersions={"rho_rel_std": dispersions["rho_rel_std"], "wind_std": dispersions["wind_std"]},
        vehicle_dispersions={"thrust_rel_std": dispersions["thrust_rel_std"],
                            "isp_rel_std": dispersions["isp_rel_std"],
                            "inertia_rel_std": dispersions["inertia_rel_std"]}
    )

    return {
        "success": result.passed,
        "speed": np.sqrt(result.v_vert**2 + result.v_horiz**2),
        "horiz_err": result.horiz_err,
        "tilt": result.tilt,
        "fuel_used": result.lcvx_fuel,
        "seed": seed,
        "contact_time": result.contact_time,
        "lcvx_status": result.lcvx_status,
        "lcvx_tf": result.lcvx_tf,
        "table": result.table if not result.passed else None  # Include table for failed cases
    }


def run_monte_carlo_parallel(cfg, dispersions: Dict, n_cases: int = 30, max_workers: int = 5) -> List[Dict]:
    """Run Monte Carlo simulations in parallel."""
    results = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for i in range(n_cases):
            seed = 1000 + i  # Deterministic seeds
            future = executor.submit(run_single_monte_carlo, cfg, dispersions, seed)
            futures[future] = seed

        for future in as_completed(futures):
            seed = futures[future]
            try:
                result = future.result()
                result["seed"] = seed
                results.append(result)
            except Exception as e:
                print(f"Case with seed={seed} failed with exception: {e}")
                results.append({"success": False, "reason": str(e), "seed": seed})

    # Sort by seed for consistent output
    results.sort(key=lambda r: r["seed"])
    return results


def main() -> int:
    # Load config
    import os
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml"))

    # Dispersion definitions (3-sigma values, but we use them as 1-sigma here)
    dispersions = {
        "pos_std": 10.0,           # m (1-sigma)
        "vel_std": 1.0,            # m/s (1-sigma)
        "att_std_deg": 1.0,        # deg (1-sigma)
        "mass_std_kg": 50.0,       # kg (1-sigma)
        "omega_std_deg_s": 0.5,    # deg/s (1-sigma)
        "rho_rel_std": 0.1,        # 10% density variation (1-sigma)
        "wind_std": 2.0,           # m/s wind (1-sigma)
        "thrust_rel_std": 0.02,    # 2% thrust variation (1-sigma)
        "isp_rel_std": 0.01,       # 1% Isp variation (1-sigma)
        "inertia_rel_std": 0.05,   # 5% inertia variation (1-sigma)
    }

    n_cases = 30

    print(f"Running {n_cases} Monte Carlo cases with ProcessPoolExecutor(max_workers=5)...")
    print("=" * 80)

    results = run_monte_carlo_parallel(cfg, dispersions, n_cases=n_cases, max_workers=5)

    # Print per-case results
    for i, result in enumerate(results):
        if result["success"]:
            status = "PASS"
        else:
            status = "FAIL"
            if "reason" in result:
                status += f" ({result['reason']})"

        print(f"Case {i+1:2d}/{n_cases}: seed={result['seed']}  {status}")
        if "speed" in result:
            print(f"         speed={result['speed']:.2f} m/s  horiz_err={result['horiz_err']:.2f} m  "
                  f"tilt={result['tilt']:.2f} deg  fuel={result['fuel_used']:.1f} kg")

        # Print detailed table for failed cases (last 25 lines)
        if not result["success"] and "table" in result and result["table"] is not None:
            print(f"         --- 1 Hz TABLE (tail 25) for seed={result['seed']} ---")
            table = result["table"]
            # Print header
            print(f"  {'t':>5}  {'|pos err|':>8}  {'|vel err|':>8}  {'tilt_ref':>8}  {'tilt_cmd':>8}  {'tilt_act':>8}  {'gimbal_x':>8}  {'gimbal_y':>8}  {'thrust':>7}  {'||K||':>7}  {'dq0':>3}  {'sat':>3}")
            print(f"  {'[s]':>5}  {'[m]':>8}  {'[m/s]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[kN]':>7}  {'':>7}  {'':>3}  {'':>3}")
            print("  " + "-"*130)
            # Print last 25 entries
            for entry in table[-25:]:
                g = [entry['gimbal_x'], entry['gimbal_y']]
                print(f"  {entry['t']:5.1f}  {entry['pos_err']:8.2f}  {entry['vel_err']:8.2f}  {entry['tilt_ref']:8.2f}  {entry['tilt_cmd']:8.2f}  {entry['tilt_act']:8.2f}  {g[0]:8.2f}  {g[1]:8.2f}  {entry['thrust']:7.1f}  {entry['Knorm']:7.3f}  {entry['dq0_sign']:>3}  {entry['sat']:>3}")
            # Print LCvX info
            print(f"         LCvX status: {result['lcvx_status']}, tf={result['lcvx_tf']:.1f}s")

    # Statistics
    speeds = [r["speed"] for r in results if "speed" in r]
    horiz_errs = [r["horiz_err"] for r in results if "horiz_err" in r]
    tilts = [r["tilt"] for r in results if "tilt" in r]
    fuels = [r["fuel_used"] for r in results if "fuel_used" in r]
    successes = [r["success"] for r in results if "success" in r]

    print("\n" + "=" * 80)
    print("MONTE CARLO STATISTICS (30 cases)")
    print("=" * 80)

    for name, data in [("Landing Speed (m/s)", speeds),
                       ("Horizontal Error (m)", horiz_errs),
                       ("Max Tilt (deg)", tilts),
                       ("Fuel Used (kg)", fuels)]:
        if data:
            arr = np.array(data)
            print(f"\n{name}:")
            print(f"  Mean:   {np.mean(arr):.3f}")
            print(f"  Std:    {np.std(arr):.3f}")
            print(f"  Min:    {np.min(arr):.3f}")
            print(f"  Max:    {np.max(arr):.3f}")
            print(f"  Median: {np.median(arr):.3f}")
            print(f"  95%ile: {np.percentile(arr, 95):.3f}")
            print(f"  99%ile: {np.percentile(arr, 99):.3f}")

    n_success = sum(successes)
    print(f"\nSuccessful landings: {n_success}/{len(successes)} ({100*n_success/len(successes):.1f}%)")

    # Convert numpy types to Python types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    results_json = convert(results)

    # Save results to JSON for later analysis
    output = {
        "n_cases": n_cases,
        "dispersions": dispersions,
        "results": results_json,
        "statistics": {
            "speed": {"mean": float(np.mean(speeds)), "std": float(np.std(speeds)),
                     "min": float(np.min(speeds)), "max": float(np.max(speeds)),
                     "median": float(np.median(speeds)),
                     "p95": float(np.percentile(speeds, 95)),
                     "p99": float(np.percentile(speeds, 99))},
            "horiz_err": {"mean": float(np.mean(horiz_errs)), "std": float(np.std(horiz_errs)),
                         "min": float(np.min(horiz_errs)), "max": float(np.max(horiz_errs)),
                         "median": float(np.median(horiz_errs)),
                         "p95": float(np.percentile(horiz_errs, 95)),
                         "p99": float(np.percentile(horiz_errs, 99))},
            "tilt": {"mean": float(np.mean(tilts)), "std": float(np.std(tilts)),
                    "min": float(np.min(tilts)), "max": float(np.max(tilts)),
                    "median": float(np.median(tilts)),
                    "p95": float(np.percentile(tilts, 95)),
                    "p99": float(np.percentile(tilts, 99))},
            "fuel_used": {"mean": float(np.mean(fuels)), "std": float(np.std(fuels)),
                         "min": float(np.min(fuels)), "max": float(np.max(fuels)),
                         "median": float(np.median(fuels)),
                         "p95": float(np.percentile(fuels, 95)),
                         "p99": float(np.percentile(fuels, 99))},
            "success_rate": float(n_success) / len(successes) if successes else 0.0,
        }
    }

    with open("monte_carlo_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\nResults saved to monte_carlo_results.json")

    # Return 0 if majority successful, else 1
    return 0 if n_success > len(successes) / 2 else 1


if __name__ == "__main__":
    sys.exit(main())