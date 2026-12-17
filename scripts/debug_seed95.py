#!/usr/bin/env python
"""
Debug script to call the EXACT run_mc.py worker function for seed 95
and print the 1 Hz table with mode (track/terminal).
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from run_mc import run_single_mc
from rlv_gnc.simulation.landing_sim import print_1hz_table

def main():
    print("=" * 80)
    print("Calling run_single_mc(seed=95) - EXACT worker from run_mc.py")
    print("=" * 80)

    # Call the exact worker function
    result = run_single_mc(seed=95)

    print(f"\nResult keys: {list(result.keys())}")
    print(f"passed: {result.get('passed')}")
    print(f"speed: {result.get('speed'):.2f}")
    print(f"horiz_err: {result.get('horiz_err'):.2f}")
    print(f"tilt: {result.get('tilt'):.2f}")
    print(f"max_gimbal: {result.get('max_gimbal'):.2f}")
    print(f"fuel_used (planned): {result.get('fuel_used'):.1f}")
    print(f"lcvx_tf: {result.get('lcvx_tf'):.2f}")
    print(f"lcvx_status: {result.get('lcvx_status')}")
    print(f"wall_time: {result.get('wall_time'):.1f}s")

    # Now we need to re-run with truth_log=True to get the 1 Hz table
    # Let's run simulate_landing directly with the same setup
    print("\n\n" + "=" * 80)
    print("Re-running with truth_log to get 1 Hz table...")
    print("=" * 80)

    # We need to reproduce the exact same simulation to get the table
    # Let's import and run the full setup from run_mc.py
    from rlv_gnc.core.config import load_config
    from rlv_gnc.simulation.landing_sim import simulate_landing
    from rlv_gnc.navigation.sensors import SensorSuite
    from rlv_gnc.navigation.mekf15 import create_mekf15
    from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize
    from rlv_gnc.dynamics.rigid_body_6dof import IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA, IDX_MASS
    from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
    from rlv_gnc.guidance.trajectory import Trajectory
    from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state

    cfg = load_config()
    np.random.seed(95)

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
    r_tgt = np.zeros(3)  # THIS IS THE BUG - should be gate target
    v_tgt = np.zeros(3)
    t_go = 42.0

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    lcvx_res = lcvx.solve(r0_nom, v0_nom, m0_nom, r_tgt, v_tgt, t_go)

    print(f"LCvX success: {lcvx_res.get('success')}")
    print(f"LCvX status: {lcvx_res.get('status')}")
    print(f"LCvX tf: {lcvx_res['time_nodes'][-1]:.2f}")
    print(f"LCvX fuel: {lcvx_res.get('fuel_used', 0):.1f}")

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

    # Run simulation WITH truth_log to get the 1 Hz table
    result = simulate_landing(
        cfg,
        x0=x0,
        seed=95,
        log_detail=False,
        truth_log=True,
        truth_log_hz=100.0,
        atmosphere_dispersions=atmosphere_dispersions,
        vehicle_dispersions=vehicle_dispersions,
        nav="mekf"
    )

    print(f"\nSimulation passed: {result.passed}")
    print(f"Contact time: {result.contact_time:.2f}s")
    print(f"v_vert: {result.v_vert:.2f}")
    print(f"v_horiz: {result.v_horiz:.2f}")
    print(f"speed: {np.sqrt(result.v_vert**2 + result.v_horiz**2):.2f}")
    print(f"horiz_err: {result.horiz_err:.2f}")
    print(f"tilt: {result.tilt:.2f}")
    print(f"max_gimbal: {result.max_gimbal:.2f}")
    print(f"lcvx_fuel (planned): {result.lcvx_fuel:.1f}")
    print(f"lcvx_tf: {result.lcvx_tf:.2f}")

    # Flown fuel = initial mass - final mass
    # The truth_log has mass at each time step
    if result.truth_log is not None and 'mass' in result.truth_log:
        m0 = result.truth_log['mass'][0]
        m_td = result.truth_log['mass'][-1]
        flown_fuel = m0 - m_td
        print(f"flown_fuel (m0 - m_td): {flown_fuel:.1f} kg")

    print("\n\n=== 1 Hz TABLE WITH MODE ===")
    # Print table with mode column
    print(f"{'t':>5}  {'|pos err|':>8}  {'|vel err|':>8}  {'tilt_ref':>8}  {'tilt_cmd':>8}  {'tilt_act':>8}  {'gimbal_x':>8}  {'gimbal_y':>8}  {'thrust':>7}  {'mode':>8}")
    print(f"{'[s]':>5}  {'[m]':>8}  {'[m/s]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[kN]':>7}  {'':>8}")
    print("-" * 115)

    # Get t_f from trajectory
    t_f = result.lcvx_tf

    for entry in result.table:
        t = entry['t']
        mode = "terminal" if t >= t_f else "track"
        print(f"{entry['t']:5.1f}  {entry['pos_err']:8.2f}  {entry['vel_err']:8.2f}  {entry['tilt_ref']:8.2f}  {entry['tilt_cmd']:8.2f}  {entry['tilt_act']:8.2f}  {entry['gimbal_x']:8.2f}  {entry['gimbal_y']:8.2f}  {entry['thrust']:7.1f}  {mode:>8}")

if __name__ == "__main__":
    main()
