#!/usr/bin/env python
"""
Diagnostic script for Monte Carlo failures.
Re-runs specific seeds and prints summary row + full 1 Hz table.
"""

from __future__ import annotations
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.landing_sim import simulate_landing, print_1hz_table

# Dispersion definitions (1-sigma values)
DISPERSIONS = {
    "pos_std": 10.0,
    "vel_std": 1.0,
    "att_std_deg": 1.0,
    "mass_std_kg": 50.0,
    "omega_std_deg_s": 0.5,
    "rho_rel_std": 0.1,
    "wind_std": 2.0,
    "thrust_rel_std": 0.02,
    "isp_rel_std": 0.01,
    "inertia_rel_std": 0.05,
}


def run_seed(seed: int, cfg=None, thrust_drop=None) -> dict:
    """Run a single seed and return summary metrics from the 1 Hz table."""
    if cfg is None:
        cfg = load_config()

    np.random.seed(seed)

    # --- Apply dispersions to initial state (same as run_mc.py) ---
    pos_disp = np.random.normal(0, DISPERSIONS["pos_std"], 3)
    vel_disp = np.random.normal(0, DISPERSIONS["vel_std"], 3)
    att_disp_deg = np.random.normal(0, DISPERSIONS["att_std_deg"], 3)
    mass_disp = np.random.normal(0, DISPERSIONS["mass_std_kg"])
    omega_disp_deg = np.random.normal(0, DISPERSIONS["omega_std_deg_s"], 3)

    from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
    from rlv_gnc.guidance.trajectory import Trajectory
    from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA, IDX_MASS
    from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize

    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=100, max_iters=cfg.guidance.max_iters_cold,
        trust_region_initial=cfg.guidance.trust_region_initial,
        trust_region_min=cfg.guidance.trust_region_min,
        virtual_control_weight=cfg.guidance.virtual_control_weight,
        glide_slope_angle_deg=cfg.guidance.glide_slope_angle_deg,
        max_tilt_deg=cfg.guidance.max_tilt_deg,
        max_omega_deg_s=cfg.guidance.max_omega_deg_s,
        solver="CLARABEL", verbose=False
    )

    r0_nom = np.array([cfg.sim.init_altitude, 0.0, cfg.sim.init_downrange])
    v0_nom = np.array(cfg.sim.init_velocity)
    m0_nom = cfg.vehicle.mass_wet
    r_tgt = np.array([10.0, 0.0, 0.0])
    v_tgt = np.array([-0.75, 0.0, 0.0])
    t_go = 42.0

    lcvx = LCvX3DOF(lcvx_cfg, cfg.vehicle, cfg.environment, cfg.guidance)
    lcvx_res = lcvx.solve(r0_nom, v0_nom, m0_nom, r_tgt, v_tgt, t_go)

    lcvx_status = lcvx_res.get("status", "failed")
    if not lcvx_res.get("success", False):
        return {"seed": seed, "lcvx_status": lcvx_status, "error": "LCvX failed", "thrust_drop": thrust_drop}

    ref = Trajectory.from_lcvx_solution(lcvx_res)
    rp0 = ref.interpolate(0.0)
    init_q = rp0.q_IB
    init_pitch = np.degrees(2.0 * init_q[2])
    init_yaw = np.degrees(2.0 * init_q[1])

    init_alt = cfg.sim.init_altitude + pos_disp[0]
    init_downrange = cfg.sim.init_downrange + pos_disp[2]
    init_vel = np.array(cfg.sim.init_velocity) + vel_disp
    init_pitch_disp = init_pitch + att_disp_deg[1]
    init_yaw_disp = init_yaw + att_disp_deg[2]
    init_roll_disp = att_disp_deg[0]
    init_mass = cfg.vehicle.mass_wet + mass_disp
    init_omega = np.radians(omega_disp_deg)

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

    # Run simulation
    result = simulate_landing(
        cfg,
        x0=x0,
        seed=seed,
        log_detail=False,
        truth_log=False,
        atmosphere_dispersions=atmosphere_dispersions,
        vehicle_dispersions=vehicle_dispersions,
        nav="mekf",
        thrust_drop=thrust_drop
    )

    # Extract metrics from 1 Hz table
    table = result.table
    if not table:
        return {"seed": seed, "lcvx_status": lcvx_status, "error": "empty table", "thrust_drop": thrust_drop}

    # Find row at/near t_f (LCvX final time)
    t_f = result.lcvx_tf
    gate_row = None
    for row in table:
        if row['t'] <= t_f + 0.6:  # allow ~0.6s margin
            gate_row = row
    if gate_row is None:
        gate_row = table[-1]

    # Saturation count
    n_sat = sum(1 for row in table if row['sat'] == 'Y')
    pct_sat = 100.0 * n_sat / len(table) if table else 0.0

    # Max values
    max_tilt = max(row['tilt_act'] for row in table)
    max_gimbal = max(max(abs(row['gimbal_x']), abs(row['gimbal_y'])) for row in table)

    # Dispersion draws
    dr0 = np.linalg.norm(pos_disp)
    dv0 = np.linalg.norm(vel_disp)
    wind_mag = np.linalg.norm(wind_scale)

    return {
        "seed": seed,
        "thrust_drop": thrust_drop,
        "lcvx_status": lcvx_status,
        "dr0": dr0,
        "dv0": dv0,
        "wind_mag": wind_mag,
        "thrust_scale": thrust_scale,
        "mass": init_mass,
        "gate_pos_err": gate_row['pos_err'],
        "gate_vel_err": gate_row['vel_err'],
        "gate_tilt": gate_row['tilt_act'],
        "max_tilt": max_tilt,
        "max_gimbal": max_gimbal,
        "pct_sat": pct_sat,
        "td_speed": np.sqrt(result.v_vert**2 + result.v_horiz**2),
        "td_horiz_err": result.horiz_err,
        "td_tilt": result.tilt,
        "table": table,
        "result": result
    }


def print_summary_row(res: dict):
    """Print one summary row for a run."""
    if "error" in res:
        td_str = f"ERROR: {res['error']}"
        print(f"{res['seed']:4d} | {res.get('thrust_drop', 'none'):>12} | {res['lcvx_status']:>12} | {td_str}")
        return

    td = res.get('thrust_drop', 'none')
    td_str = f"({td[0]}s, {td[1]:.2f}x)" if td else "none"
    print(f"{res['seed']:4d} | {td_str:>12} | {res['lcvx_status']:>12} | "
          f"{res['dr0']:6.2f} | {res['dv0']:5.2f} | {res['wind_mag']:5.2f} | {res['thrust_scale']:.3f} | {res['mass']:7.1f} | "
          f"{res['gate_pos_err']:6.2f} | {res['gate_vel_err']:6.2f} | {res['gate_tilt']:5.2f} | {res['result'].nav_pos_err if hasattr(res['result'], 'nav_pos_err') else 0:6.2f} | "
          f"{res['pct_sat']:5.1f} | {res['result'].contact_time:5.1f} | "
          f"{res['td_speed']:6.2f} | {res['td_horiz_err']:6.2f} | {res['td_tilt']:5.2f}")


def main():
    cfg = load_config()

    # Failed seeds: 1, 25, 55, 66, 93, 96 (marginal), 95 (catastrophic)
    failed_seeds = [1, 25, 55, 66, 93, 96, 95]
    # Passing seeds: 0, 2, 3, 4, 5, 6, 7, 8, 9, 10
    passing_seeds = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    # Thrust drop case: step 13 - (15 s, 0.90x)
    thrust_drop_case = (15.0, 0.90)

    all_seeds = failed_seeds + passing_seeds

    print("=" * 160)
    print(f"{'seed':>4} | {'thrust_drop':>12} | {'lcvx status':>12} | "
          f"{'|dr0|':>6} | {'|dv0|':>5} | {'wind':>5} | {'thr_sc':>6} | {'mass':>7} | "
          f"{'gate_pos':>6} | {'gate_vel':>6} | {'gate_tilt':>5} | {'nav_pos':>6} | "
          f"{'%sat':>5} | {'td_dur':>5} | {'td_spd':>6} | {'td_horiz':>6} | {'td_tilt':>5}")
    print(f"{'':>4} | {'':>12} | {'':>12} | "
          f"{'[m]':>6} | {'[m/s]':>5} | {'[m/s]':>5} | {'':>6} | {'[kg]':>7} | "
          f"{'[m]':>6} | {'[m/s]':>6} | {'[deg]':>5} | {'[m]':>6} | "
          f"{'':>5} | {'[s]':>5} | {'[m/s]':>6} | {'[m]':>6} | {'[deg]':>5}")
    print("-" * 160)

    results = {}

    # Run all normal seeds
    for seed in all_seeds:
        res = run_seed(seed, cfg)
        results[(seed, None)] = res
        print_summary_row(res)

    # Run thrust_drop case (use seed 0 for consistency)
    res_td = run_seed(0, cfg, thrust_drop=thrust_drop_case)
    results[(0, thrust_drop_case)] = res_td
    print_summary_row(res_td)

    # Full 1 Hz table for seed 95
    print("\n\n=== FULL 1 Hz TABLE FOR SEED 95 ===")
    res95 = results[(95, None)]
    if "table" in res95:
        print_1hz_table(res95['table'])

    # Full 1 Hz table for thrust_drop case
    print("\n\n=== FULL 1 Hz TABLE FOR THRUST_DROP (seed 0, t=15s, 0.90x) ===")
    if "table" in res_td:
        print_1hz_table(res_td['table'])


if __name__ == "__main__":
    main()