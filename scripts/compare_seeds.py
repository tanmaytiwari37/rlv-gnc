#!/usr/bin/env python
"""
Compare BEFORE vs AFTER for specific seeds (95, 6, 66, 93, 1).
Runs them via the run_mc worker and prints speed / horiz / tilt / flown fuel.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_mc import run_single_mc


def main():
    seeds_to_test = [95, 6, 66, 93, 1]

    print("=" * 100)
    print("BEFORE vs AFTER comparison for seeds:", seeds_to_test)
    print("Running each seed via run_mc worker...")
    print("=" * 100)

    print(f"\n{'Seed':>4} | {'Passed':>6} | {'Speed':>7} | {'Horiz Err':>10} | {'Tilt':>7} | {'Flown Fuel':>11} | {'Planned Fuel':>12}")
    print(f"{'':>4} | {'':>6} | {'[m/s]':>7} | {'[m]':>10} | {'[deg]':>7} | {'[kg]':>11} | {'[kg]':>12}")
    print("-" * 100)

    results = {}
    for seed in seeds_to_test:
        result = run_single_mc(seed)
        results[seed] = result

        passed = "PASS" if result.get('passed', False) else "FAIL"
        speed = result.get('speed', 0)
        horiz_err = result.get('horiz_err', 0)
        tilt = result.get('tilt', 0)
        fuel_used = result.get('fuel_used', 0)
        fuel_planned = result.get('fuel_planned', 0)

        print(f"{seed:4d} | {passed:>6} | {speed:7.2f} | {horiz_err:10.2f} | {tilt:7.2f} | {fuel_used:11.1f} | {fuel_planned:12.1f}")

    print("\n\n=== DETAILED TABLE FOR SEED 95 (STILL FAILING) ===")
    # Re-run seed 95 with truth_log to get table
    from run_mc import DISPERSIONS

    from rlv_gnc.core.config import load_config
    from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state
    from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
    from rlv_gnc.guidance.trajectory import Trajectory
    from rlv_gnc.simulation.landing_sim import simulate_landing

    cfg = load_config()
    np.random.seed(95)

    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim
    guidance_cfg = cfg.guidance

    pos_disp = np.random.normal(0, DISPERSIONS["pos_std"], 3)
    vel_disp = np.random.normal(0, DISPERSIONS["vel_std"], 3)
    att_disp_deg = np.random.normal(0, DISPERSIONS["att_std_deg"], 3)
    mass_disp = np.random.normal(0, DISPERSIONS["mass_std_kg"])
    omega_disp_deg = np.random.normal(0, DISPERSIONS["omega_std_deg_s"], 3)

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

    sim_result = simulate_landing(
        cfg,
        x0=x0,
        seed=95,
        log_detail=False,
        truth_log=True,
        truth_log_hz=100.0,
        atmosphere_dispersions=atmosphere_dispersions,
        vehicle_dispersions=vehicle_dispersions,
        nav="mekf",
        verbose=False
    )

    t_f = sim_result.lcvx_tf
    table = sim_result.table

    print(f"\n{'t':>5}  {'|pos err|':>8}  {'|vel err|':>8}  {'tilt_ref':>8}  {'tilt_cmd':>8}  {'tilt_act':>8}  {'gimbal_x':>8}  {'gimbal_y':>8}  {'thrust':>7}  {'mode':>8}")
    print(f"{'[s]':>5}  {'[m]':>8}  {'[m/s]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[kN]':>7}  {'':>8}")
    print("-" * 115)

    for entry in table:
        t = entry['t']
        mode = "terminal" if t >= t_f else "track"
        print(f"{entry['t']:5.1f}  {entry['pos_err']:8.2f}  {entry['vel_err']:8.2f}  {entry['tilt_ref']:8.2f}  {entry['tilt_cmd']:8.2f}  {entry['tilt_act']:8.2f}  {entry['gimbal_x']:8.2f}  {entry['gimbal_y']:8.2f}  {entry['thrust']:7.1f}  {mode:>8}")


if __name__ == "__main__":
    main()