#!/usr/bin/env python
"""
Test that FIX A is active in run_mc path: tilt_ref == 0 after t_f.
This test goes through the run_mc worker for one seed and asserts
that tilt_ref is zero (or very close to zero) after the LCvX final time t_f.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_mc import run_single_mc

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.landing_sim import simulate_landing


@pytest.mark.slow
def test_tilt_ref_zero_after_tf():
    """Test that tilt_ref == 0 for t >= t_f in the run_mc worker path."""
    # Use seed 0 (a passing seed) for this test
    seed = 0

    # Run the exact run_mc worker
    result = run_single_mc(seed)

    # Verify the simulation passed
    assert result["passed"], f"Seed {seed} should pass but failed: speed={result['speed']:.2f}, horiz_err={result['horiz_err']:.2f}, tilt={result['tilt']:.2f}"

    # Now re-run with truth_log to get the 1 Hz table
    cfg = load_config()
    np.random.seed(seed)

    from run_mc import DISPERSIONS

    from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state
    from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
    from rlv_gnc.guidance.trajectory import Trajectory

    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim
    guidance_cfg = cfg.guidance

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

    # Check that tilt_ref == 0 for all t >= t_f
    t_f = sim_result.lcvx_tf
    table = sim_result.table

    print(f"LCvX final time t_f = {t_f:.2f}s")
    print(f"Number of 1 Hz log entries: {len(table)}")

    violations = []
    for entry in table:
        t = entry['t']
        tilt_ref = entry['tilt_ref']
        if t >= t_f:
            if abs(tilt_ref) > 1e-6:  # Allow tiny numerical noise
                violations.append((t, tilt_ref))

    if violations:
        print("VIOLATIONS: tilt_ref != 0 after t_f:")
        for t, tilt in violations:
            print(f"  t={t:.1f}s: tilt_ref={tilt:.6f} deg")
        assert False, f"Found {len(violations)} violations of tilt_ref == 0 after t_f"

    print(f"PASS: tilt_ref == 0 for all {len([e for e in table if e['t'] >= t_f])} entries with t >= t_f")

    # Also verify that t_f is set in the trajectory
    assert ref.t_f is not None, "Trajectory.t_f should be set from LCvX solution"
    assert abs(ref.t_f - t_f) < 1e-6, f"Trajectory.t_f ({ref.t_f}) should match LCvX t_f ({t_f})"
    print(f"PASS: Trajectory.t_f = {ref.t_f:.2f}s is automatically set from LCvX solution")


if __name__ == "__main__":
    test_tilt_ref_zero_after_tf()
    print("\nAll tests passed!")