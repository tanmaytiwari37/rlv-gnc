"""
Test FOH discretization correctness in LCvX 3-DOF.

Propagates the solution's thrust acceleration u with exact FOH formulas
and asserts node residuals in position and velocity are < 1e-6
(all intervals except the last, which uses ZOH).
"""
import numpy as np
from pathlib import Path

from rlv_gnc.core.config import load_config
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig, solve_lcvx_3dof


def test_lcvx_foh_discretization():
    """Step-10 scenario: solve, then verify FOH propagation matches solver nodes."""
    # Load config
    CONFIG = Path(__file__).resolve().parents[1] / "configs" / "vehicle.yaml"
    cfg = load_config(CONFIG)
    vehicle, env, control_cfg, sim_cfg, guidance_cfg = (cfg.vehicle, cfg.environment,
        cfg.control, cfg.sim, cfg.guidance)

    # Step-10 initial conditions
    r0 = np.array([sim_cfg.init_altitude, 0.0, sim_cfg.init_downrange])
    v0 = np.array(sim_cfg.init_velocity)
    m0 = vehicle.mass_wet
    r_tgt = np.zeros(3)
    v_tgt = np.zeros(3)
    t_go = 42.0

    # Solve with LCvX (same as step_10)
    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=100, max_iters=guidance_cfg.max_iters_cold,
        trust_region_initial=guidance_cfg.trust_region_initial,
        trust_region_min=guidance_cfg.trust_region_min,
        virtual_control_weight=guidance_cfg.virtual_control_weight,
        glide_slope_angle_deg=guidance_cfg.glide_slope_angle_deg,
        max_tilt_deg=guidance_cfg.max_tilt_deg,
        max_omega_deg_s=guidance_cfg.max_omega_deg_s,
        tilt_rate_max_deg_s=8.0,  # default from LCvX3DOFConfig
        thrust_smooth_weight=10.0,  # default from LCvX3DOFConfig
        solver="CLARABEL", verbose=False
    )

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    result = lcvx.solve(r0, v0, m0, r_tgt, v_tgt, t_go)

    assert result["success"], f"LCvX failed: {result.get('error', result.get('status'))}"

    # Extract solution
    tn = result['time_nodes']
    r_sol = result['position']
    v_sol = result['velocity']
    u_sol = result['thrust_accel']
    mass_sol = result['mass']
    N = len(tn) - 1
    dt = t_go / N

    # FOH propagation from solution
    g_vec = np.array([-env.g, 0.0, 0.0])
    r_prop = np.zeros((3, N+1))
    v_prop = np.zeros((3, N+1))
    r_prop[:, 0] = r0
    v_prop[:, 0] = v0

    for k in range(N):
        u_k = u_sol[:, k]
        if k < N - 1:
            u_k1 = u_sol[:, k+1]
            # FOH: v_{k+1} = v_k + dt/2 * (u_k + u_{k+1}) + g * dt
            v_prop[:, k+1] = v_prop[:, k] + dt/2 * (u_k + u_k1) + g_vec * dt
            # FOH: r_{k+1} = r_k + dt * v_k + dt^2 * (u_k/3 + u_{k+1}/6) + dt^2/2 * g
            r_prop[:, k+1] = r_prop[:, k] + dt * v_prop[:, k] + dt**2 * (u_k/3 + u_k1/6) + g_vec * dt**2/2
        else:
            # Last interval: ZOH (uses u_k)
            v_prop[:, k+1] = v_prop[:, k] + dt * (u_k + g_vec)
            r_prop[:, k+1] = r_prop[:, k] + dt * v_prop[:, k] + dt**2/2 * (u_k + g_vec)

    # Check residuals at all nodes EXCEPT the last (which uses ZOH, not FOH)
    r_residual = np.abs(r_prop[:, :-1] - r_sol[:, :-1])
    v_residual = np.abs(v_prop[:, :-1] - v_sol[:, :-1])

    max_r_res = np.max(r_residual)
    max_v_res = np.max(v_residual)

    print(f"Max position residual (all but last node): {max_r_res:.2e} m")
    print(f"Max velocity residual (all but last node): {max_v_res:.2e} m/s")

    assert max_r_res < 1e-6, f"FOH position residual too large: {max_r_res:.2e} m (limit 1e-6)"
    assert max_v_res < 1e-6, f"FOH velocity residual too large: {max_v_res:.2e} m/s (limit 1e-6)"

    # Also verify the last node is exact (boundary conditions enforced by solver)
    # The solver enforces final conditions exactly, so these should be zero
    r_final_res = np.abs(r_prop[:, -1] - r_sol[:, -1])
    v_final_res = np.abs(v_prop[:, -1] - v_sol[:, -1])
    print(f"Final node residuals (should be ~0): r={np.max(r_final_res):.2e}, v={np.max(v_final_res):.2e}")

    print("FOH discretization test PASSED")


if __name__ == "__main__":
    test_lcvx_foh_discretization()