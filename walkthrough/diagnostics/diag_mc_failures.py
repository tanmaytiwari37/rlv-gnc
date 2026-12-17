#!/usr/bin/env python
"""
Diagnostic script for Monte Carlo failures.
Re-runs specific seeds using the run_mc worker and prints summary row + full 1 Hz table.
"""

from __future__ import annotations
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))

from run_mc import run_single_mc
from rlv_gnc.simulation.landing_sim import simulate_landing, print_1hz_table
from rlv_gnc.core.config import load_config


def run_seed_with_table(seed: int, cfg=None) -> dict:
    """Run a single seed using run_mc worker and also get the 1 Hz table."""
    if cfg is None:
        cfg = load_config()

    # Call the exact run_mc worker
    result = run_single_mc(seed)

    # Also run with truth_log to get the table for printing
    # We need to re-run with the same setup to get the table
    # The run_single_mc already runs with truth_log=True, so we can extract table from it
    # But run_single_mc doesn't return the table. Let's run simulate_landing directly
    # with the same dispersions to get the table.

    # Re-run with the same setup to get the table
    np.random.seed(seed)

    from run_mc import DISPERSIONS
    from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
    from rlv_gnc.guidance.trajectory import Trajectory
    from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state

    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim
    guidance_cfg = cfg.guidance
    sensor_cfg = cfg.sensors

    # Apply dispersions (same as run_mc.py)
    pos_disp = np.random.normal(0, DISPERSIONS["pos_std"], 3)
    vel_disp = np.random.normal(0, DISPERSIONS["vel_std"], 3)
    att_disp_deg = np.random.normal(0, DISPERSIONS["att_std_deg"], 3)
    mass_disp = np.random.normal(0, DISPERSIONS["mass_std_kg"])
    omega_disp_deg = np.random.normal(0, DISPERSIONS["omega_std_deg_s"], 3)

    # Solve LCvX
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
    # Gate target
    r_tgt = np.array([10.0, 0.0, 0.0])
    v_tgt = np.array([-0.75, 0.0, 0.0])
    t_go = 42.0

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    lcvx_res = lcvx.solve(r0_nom, v0_nom, m0_nom, r_tgt, v_tgt, t_go)

    ref = Trajectory.from_lcvx_solution(lcvx_res)
    rp0 = ref.interpolate(0.0)
    init_q = rp0.q_IB
    init_pitch = np.degrees(2.0 * init_q[2])
    init_yaw = np.degrees(2.0 * init_q[1])

    init_alt = sim_cfg.init_altitude + pos_disp[0]
    init_downrange = sim_cfg.init_downrange + pos_disp[2]
    init_vel = np.array(sim_cfg.init_velocity) + vel_disp
    init_pitch_disp = init_pitch + att_disp_deg[1]
    init_yaw_disp = init_yaw + att_disp_deg[2]
    init_roll_disp = att_disp_deg[0]
    init_mass = vehicle.mass_wet + mass_disp
    init_omega = np.radians(omega_disp_deg)

    x0 = make_initial_state(init_alt, init_downrange, init_vel,
                           (init_roll_disp, init_pitch_disp, init_yaw_disp), init_omega, init_mass)

    rho_scale = 1.0 + np.random.normal(0, DISPERSIONS["rho_rel_std"])
    wind_scale = np.random.normal(0, DISPERSIONS["wind_std"], 3)
    atmosphere_dispersions = {"rho_rel_std": DISPERSIONS["rho_rel_std"], "wind_std": DISPERSIONS["wind_std"]}

    thrust_scale = 1.0 + np.random.normal(0, DISPERSIONS["thrust_rel_std"])
    isp_scale = 1.0 + np.random.normal(0, DISPERSIONS["isp_rel_std"])
    inertia_scale = 1.0 + np.random.normal(0, DISPERSIONS["inertia_rel_std"])
    vehicle_dispersions = {
        "thrust_rel_std": DISPERSIONS["thrust_rel_std"],
        "isp_rel_std": DISPERSIONS["isp_rel_std"],
        "inertia_rel_std": DISPERSIONS["inertia_rel_std"]
    }

    # Run simulation with truth_log to get table
    sim_result = simulate_landing(
        cfg,
        x0=x0,
        seed=seed,
        log_detail=False,
        truth_log=True,
        truth_log_hz=100.0,
        atmosphere_dispersions=atmosphere_dispersions,
        vehicle_dispersions=vehicle_dispersions,
        nav="mekf",
        verbose=False
    )

    # Add table to result
    result['table'] = sim_result.table
    result['lcvx_tf'] = sim_result.lcvx_tf

    return result


def print_summary_row(res: dict):
    """Print one summary row for a run."""
    if "error" in res:
        print(f"{res['seed']:4d} | ERROR: {res['error']}")
        return

    td = res.get('thrust_drop')
    if td is not None:
        td_str = f"({td[0]}s, {td[1]:.2f}x)"
    else:
        td_str = "none"
    print(f"{res['seed']:4d} | {td_str:>12} | {res.get('lcvx_status', 'unknown'):>12} | "
          f"speed={res.get('speed', 0):.2f} | horiz_err={res.get('horiz_err', 0):.2f} | "
          f"tilt={res.get('tilt', 0):.2f} | max_gimbal={res.get('max_gimbal', 0):.2f} | "
          f"fuel_flown={res.get('fuel_used', 0):.1f} | fuel_planned={res.get('fuel_planned', 0):.1f}")


def print_table_with_mode(table, lcvx_tf):
    """Print the 1 Hz log table with mode column."""
    print(f"\n{'t':>5}  {'|pos err|':>8}  {'|vel err|':>8}  {'tilt_ref':>8}  {'tilt_cmd':>8}  {'tilt_act':>8}  {'gimbal_x':>8}  {'gimbal_y':>8}  {'thrust':>7}  {'mode':>8}")
    print(f"{'[s]':>5}  {'[m]':>8}  {'[m/s]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[kN]':>7}  {'':>8}")
    print("-" * 115)

    for entry in table:
        t = entry['t']
        mode = "terminal" if t >= lcvx_tf else "track"
        print(f"{entry['t']:5.1f}  {entry['pos_err']:8.2f}  {entry['vel_err']:8.2f}  {entry['tilt_ref']:8.2f}  {entry['tilt_cmd']:8.2f}  {entry['tilt_act']:8.2f}  {entry['gimbal_x']:8.2f}  {entry['gimbal_y']:8.2f}  {entry['thrust']:7.1f}  {mode:>8}")


def main():
    cfg = load_config()

    # Failed seeds: 1, 25, 55, 66, 93, 96 (marginal), 95 (catastrophic)
    failed_seeds = [1, 25, 55, 66, 93, 96, 95]
    # Passing seeds: 0, 2, 3, 4, 5, 6, 7, 8, 9, 10
    passing_seeds = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    all_seeds = failed_seeds + passing_seeds

    print("=" * 120)
    print(f"{'seed':>4} | {'thrust_drop':>12} | {'lcvx status':>12} | "
          f"{'speed':>6} | {'horiz_err':>9} | {'tilt':>6} | {'max_gimbal':>10} | {'fuel_flown':>10} | {'fuel_plan':>9}")
    print(f"{'':>4} | {'':>12} | {'':>12} | "
          f"{'[m/s]':>6} | {'[m]':>9} | {'[deg]':>6} | {'[deg]':>10} | {'[kg]':>10} | {'[kg]':>9}")
    print("-" * 120)

    results = {}

    for seed in all_seeds:
        res = run_seed_with_table(seed, cfg)
        results[seed] = res
        print_summary_row(res)

    # Full 1 Hz table for seed 95
    print("\n\n=== FULL 1 Hz TABLE FOR SEED 95 ===")
    res95 = results[95]
    if "table" in res95:
        print_table_with_mode(res95['table'], res95['lcvx_tf'])


if __name__ == "__main__":
    main()