#!/usr/bin/env python
"""
STEP 07: Jacobian Verification (A = df/dx, B = df/du)
=====================================================

What we are checking: Compare TV-LQR Jacobians against finite differences at 3 test states.
Print max relative error per block (dv/dq, dq/dw, dw/dw, etc.).

Why it matters for landing a rocket: SCvx and TV-LQR linearize dynamics for
optimization and control. Wrong Jacobians = wrong linear model = optimizer
converges to wrong solution or controller is unstable.

Key equations:
- A = df/dx (12x12 for MRP state)
- B = df/du (12x4)
- Central difference: df/dx ≈ (f(x+h) - f(x-h)) / (2h)
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS
)

# Project imports
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, ControlConfig, SimConfig, load_config
from rlv_gnc.dynamics.rigid_body_6dof import (
    make_initial_state, rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA, IDX_MASS, State6DOF
)
from rlv_gnc.control.tv_lqr import TVLQR, TVLQRConfig
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_exp


def mrp_state_derivative(x_mrp: np.ndarray, u: np.ndarray, t: float,
                         vehicle, env, rho, wind) -> np.ndarray:
    """
    Compute 12-state derivative for MRP representation.
    x_mrp = [r_I(3), v_I(3), sigma(3), omega_B(3)]
    u = [thrust_cmd, gimbal_x, gimbal_y, gimbal_z] where thrust_cmd in [0,1] maps to [thrust_min, thrust_max]
    Returns 12-state derivative [v_I(3), a_I(3), sigma_dot(3), omega_dot_B(3)]
    """
    from rlv_gnc.dynamics.rigid_body_6dof import rigid_body_ode
    from rlv_gnc.core.quaternion import quat_normalize

    # Convert 12-state MRP to 14-state full
    r_I = x_mrp[0:3]
    v_I = x_mrp[3:6]
    sigma = x_mrp[6:9]
    omega_B = x_mrp[9:12]

    # MRP to quaternion
    sigma_sq = np.dot(sigma, sigma)
    q0 = (1 - sigma_sq) / (1 + sigma_sq)
    qv = 2 * sigma / (1 + sigma_sq)
    q = np.array([q0, qv[0], qv[1], qv[2]])

    # Full 14-state
    state = np.empty(14)
    state[IDX_POS] = r_I
    state[IDX_VEL] = v_I
    state[IDX_QUAT] = q
    state[IDX_OMEGA] = omega_B
    state[IDX_MASS] = vehicle.mass_wet  # Use wet mass for linearization

    # Compute actual thrust and gimbal from control input (matching TV-LQR convention)
    thrust_cmd = np.clip(u[0], 0.0, 1.0)
    thrust_actual = vehicle.thrust_min + thrust_cmd * (vehicle.thrust_max - vehicle.thrust_min)
    gimbal_actual = u[1:4]

    # Call full ODE
    xdot = rigid_body_ode(state, u, t, vehicle, env, rho, wind, thrust_actual, gimbal_actual)

    # Extract 12-state derivative
    # Position derivative = velocity
    r_dot = xdot[IDX_POS]
    v_dot = xdot[IDX_VEL]

    # MRP derivative from quaternion derivative
    # sigma_dot = 0.25 * B(sigma) @ omega
    B_mat = mrp_kinematics_matrix(sigma)
    sigma_dot = 0.25 * B_mat @ omega_B

    omega_dot = xdot[IDX_OMEGA]

    return np.concatenate([r_dot, v_dot, sigma_dot, omega_dot])


def mrp_kinematics_matrix(sigma: np.ndarray) -> np.ndarray:
    """B matrix for MRP kinematics: sigma_dot = 0.25 * B @ omega"""
    skew = np.array([
        [0, -sigma[2], sigma[1]],
        [sigma[2], 0, -sigma[0]],
        [-sigma[1], sigma[0], 0]
    ])
    B = (1 - np.dot(sigma, sigma)) * np.eye(3) + 2 * skew + 2 * np.outer(sigma, sigma)
    return B


def finite_diff_jacobian_12(f, x, u, t, vehicle, env, rho, wind, h=1e-6):
    """Compute 12x12 and 12x4 Jacobian via central finite differences."""
    n = 12
    m = 4
    A_fd = np.zeros((n, n))
    B_fd = np.zeros((n, m))

    f0 = f(x, u, t, vehicle, env, rho, wind)

    # df/dx
    for i in range(n):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += h
        x_minus[i] -= h
        f_plus = f(x_plus, u, t, vehicle, env, rho, wind)
        f_minus = f(x_minus, u, t, vehicle, env, rho, wind)
        A_fd[:, i] = (f_plus - f_minus) / (2*h)

    # df/du
    for j in range(m):
        u_plus = u.copy()
        u_minus = u.copy()
        u_plus[j] += h
        u_minus[j] -= h
        f_plus = f(x, u_plus, t, vehicle, env, rho, wind)
        f_minus = f(x, u_minus, t, vehicle, env, rho, wind)
        B_fd[:, j] = (f_plus - f_minus) / (2*h)

    return A_fd, B_fd


def compare_jacobians(A_analytic, B_analytic, A_fd, B_fd, name=""):
    """Compare analytic vs FD Jacobians, print block errors."""
    print(f"\n  {name} Jacobian Comparison:")
    A_err = np.abs(A_analytic - A_fd)
    B_err = np.abs(B_analytic - B_fd)
    A_rel = A_err / (np.abs(A_fd) + 1e-12)
    B_rel = B_err / (np.abs(B_fd) + 1e-12)

    max_A_rel = np.max(A_rel)
    max_B_rel = np.max(B_rel)
    print(f"    max|A_rel| = {max_A_rel:.3e}")
    print(f"    max|B_rel| = {max_B_rel:.3e}")

    # Block structure for 12-state MRP: [pos(3), vel(3), sigma(3), omega(3)]
    blocks = {
        "dv/dp (3x3)": (slice(3, 6), slice(0, 3)),
        "dv/dv (3x3)": (slice(3, 6), slice(3, 6)),
        "dv/dsigma (3x3)": (slice(3, 6), slice(6, 9)),
        "dv/domega (3x3)": (slice(3, 6), slice(9, 12)),
        "dsigma/dp (3x3)": (slice(6, 9), slice(0, 3)),
        "dsigma/dv (3x3)": (slice(6, 9), slice(3, 6)),
        "dsigma/dsigma (3x3)": (slice(6, 9), slice(6, 9)),
        "dsigma/domega (3x3)": (slice(6, 9), slice(9, 12)),
        "domega/dp (3x3)": (slice(9, 12), slice(0, 3)),
        "domega/dv (3x3)": (slice(9, 12), slice(3, 6)),
        "domega/dsigma (3x3)": (slice(9, 12), slice(6, 9)),
        "domega/domega (3x3)": (slice(9, 12), slice(9, 12)),
    }

    print("    Block max relative errors (A):")
    for block_name, (rs, cs) in blocks.items():
        if rs.stop <= A_rel.shape[0] and cs.stop <= A_rel.shape[1]:
            block_err = np.max(A_rel[rs, cs])
            status = "OK" if block_err < 1e-2 else "HIGH"
            print(f"      {block_name}: {block_err:.3e} [{status}]")

    # B blocks: [dp/du, dv/du, dsigma/du, domega/du]
    B_blocks = {
        "dp/du (3x4)": (slice(0, 3), slice(0, 4)),
        "dv/du (3x4)": (slice(3, 6), slice(0, 4)),
        "dsigma/du (3x4)": (slice(6, 9), slice(0, 4)),
        "domega/du (3x4)": (slice(9, 12), slice(0, 4)),
    }

    print("    Block max relative errors (B):")
    for block_name, (rs, cs) in B_blocks.items():
        if rs.stop <= B_rel.shape[0] and cs.stop <= B_rel.shape[1]:
            block_err = np.max(B_rel[rs, cs])
            status = "OK" if block_err < 1e-2 else "HIGH"
            print(f"      {block_name}: {block_err:.3e} [{status}]")

    return max_A_rel, max_B_rel


def main() -> int:
    print_banner(
        7, "Jacobian Verification",
        "Compare TV-LQR Jacobians vs finite differences at 3 states",
        "Wrong Jacobians = SCvx/TV-LQR linear model wrong = optimization/control fails",
        "A = df/dx, B = df/du; Central diff: (f(x+h)-f(x-h))/(2h)"
    )

    all_passed = True

    # Load config from YAML file (project root)
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim

    # TV-LQR setup
    tvlqr_cfg = TVLQRConfig(control_rate=control_cfg.control_rate)
    tvlqr = TVLQR(tvlqr_cfg, vehicle, control_cfg, sim_cfg)

    # Test states (using TrajectoryPoint-like objects)
    from rlv_gnc.guidance.trajectory import TrajectoryPoint

    # We need mass for the test states
    test_mass = vehicle.mass_wet

    test_states = [
        ("Upright hover", TrajectoryPoint(
            t=0.0, r_I=np.array([100.0, 0.0, 0.0]),
            v_I=np.array([0.0, 0.0, 0.0]),
            q_IB=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_B=np.array([0.0, 0.0, 0.0]),
            thrust=vehicle.mass_wet * env.g,
            gimbal=np.zeros(3),
            mass=test_mass
        )),
        ("Tilted descent", TrajectoryPoint(
            t=10.0, r_I=np.array([500.0, 100.0, -200.0]),
            v_I=np.array([-20.0, -10.0, 5.0]),
            q_IB=quat_exp(np.radians([0.0, 10.0, 5.0])),
            omega_B=np.array([0.01, -0.02, 0.005]),
            thrust=600000.0,
            gimbal=np.radians([2.0, 1.0, 0.0]),
            mass=test_mass
        )),
        ("High horizontal velocity", TrajectoryPoint(
            t=20.0, r_I=np.array([200.0, 300.0, -500.0]),
            v_I=np.array([-10.0, -30.0, 20.0]),
            q_IB=quat_exp(np.radians([5.0, 15.0, -10.0])),
            omega_B=np.array([0.05, 0.03, -0.02]),
            thrust=800000.0,
            gimbal=np.radians([5.0, 3.0, 1.0]),
            mass=test_mass
        )),
    ]

    # --- 1. TV-LQR Jacobians ---
    print("\n  1. TV-LQR Jacobians (linearize_dynamics):")

    t = 0.0
    rho = 1.225
    wind = np.zeros(3)
    dt = 1.0 / control_cfg.control_rate  # 0.02s for 50Hz

    for name, ref_point in test_states:
        print(f"\n    Test state: {name}")

        # Get TV-LQR linearization (returns discrete-time Ad, Bd)
        Ad_tvlqr, Bd_tvlqr = tvlqr.linearize_dynamics(ref_point, vehicle)

        # Create 12-state MRP representation for FD using ref_point's control and mass
        q_ref = ref_point.q_IB
        q0 = q_ref[0]
        sigma_ref = q_ref[1:] / (1 + q0) if q0 > 0 else q_ref[1:] / (1 - q0)

        x_mrp = np.concatenate([
            ref_point.r_I,
            ref_point.v_I,
            sigma_ref,
            ref_point.omega_B
        ])

        # Reference control from trajectory point - MATCH TV-LQR's convention
        # TV-LQR uses: thrust_cmd = thrust / thrust_max (NOT normalized to [thrust_min, thrust_max])
        u_ref = np.array([
            ref_point.thrust / vehicle.thrust_max,  # Match TV-LQR convention
            ref_point.gimbal[0],
            ref_point.gimbal[1],
            ref_point.gimbal[2],
        ])

        # Get FD Jacobian for 12-state MRP (continuous-time)
        A_fd_cont, B_fd_cont = finite_diff_jacobian_12(
            mrp_state_derivative, x_mrp, u_ref, t, vehicle, env, rho, wind
        )

        # Discretize FD matrices using same dt as TV-LQR (FOH: Ad = I + dt*A, Bd = dt*B)
        n = 12
        A_fd = np.eye(n) + dt * A_fd_cont
        B_fd = dt * B_fd_cont

        print(f"    TV-LQR Ad shape: {Ad_tvlqr.shape}, Bd shape: {Bd_tvlqr.shape}")
        print(f"    FD Ad shape: {A_fd.shape}, Bd shape: {B_fd.shape}")

        max_A, max_B = compare_jacobians(Ad_tvlqr, Bd_tvlqr, A_fd, B_fd, f"TV-LQR ({name})")

        if max_A > 1e-2 or max_B > 1e-2:
            all_passed = False
            print_fail_causes([
                f"rlv_gnc/control/tv_lqr.py: linearize_dynamics Jacobian mismatch for {name}",
                "Linearization point or method differs from FD",
                "Check FOH discretization vs continuous FD"
            ])

    # --- 2. Detailed block comparison at one state ---
    print("\n  2. Detailed Block Analysis (Tilted Descent state):")
    ref_point = test_states[1][1]
    q_ref = ref_point.q_IB
    q0 = q_ref[0]
    sigma_ref = q_ref[1:] / (1 + q0) if q0 > 0 else q_ref[1:] / (1 - q0)

    x_mrp = np.concatenate([
        ref_point.r_I,
        ref_point.v_I,
        sigma_ref,
        ref_point.omega_B
    ])

    A_tvlqr, B_tvlqr = tvlqr.linearize_dynamics(ref_point, vehicle)

    # Use same control convention as TV-LQR
    u_ref = np.array([
        ref_point.thrust / vehicle.thrust_max,  # Match TV-LQR convention
        ref_point.gimbal[0],
        ref_point.gimbal[1],
        ref_point.gimbal[2],
    ])

    A_fd_cont, B_fd_cont = finite_diff_jacobian_12(
        mrp_state_derivative, x_mrp, u_ref, t, vehicle, env, rho, wind
    )
    # Discretize
    n = 12
    A_fd = np.eye(n) + dt * A_fd_cont
    B_fd = dt * B_fd_cont

    compare_jacobians(A_tvlqr, B_tvlqr, A_fd, B_fd, "TV-LQR Detailed")

    # --- 3. Save comparison plot ---
    print("\n  3. Saving Jacobian comparison plot...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Jacobian Comparison: TV-LQR Analytic vs Finite Difference")

    # A matrix heatmap
    ax = axes[0, 0]
    im = ax.imshow(np.abs(A_tvlqr), aspect='auto', cmap='viridis')
    ax.set_title('|A_analytic|')
    ax.set_xlabel('State')
    ax.set_ylabel('State')
    plt.colorbar(im, ax=ax)

    ax = axes[0, 1]
    im = ax.imshow(np.abs(A_fd), aspect='auto', cmap='viridis')
    ax.set_title('|A_FD|')
    ax.set_xlabel('State')
    ax.set_ylabel('State')
    plt.colorbar(im, ax=ax)

    # Relative error
    ax = axes[1, 0]
    A_rel = np.abs(A_tvlqr - A_fd) / (np.abs(A_fd) + 1e-12)
    im = ax.imshow(np.clip(A_rel, 0, 1), aspect='auto', cmap='hot', vmax=1)
    ax.set_title('|A_rel| (clipped at 1)')
    ax.set_xlabel('State')
    ax.set_ylabel('State')
    plt.colorbar(im, ax=ax)

    # B matrix
    ax = axes[1, 1]
    B_rel = np.abs(B_tvlqr - B_fd) / (np.abs(B_fd) + 1e-12)
    im = ax.imshow(np.clip(B_rel, 0, 1), aspect='auto', cmap='hot', vmax=1)
    ax.set_title('|B_rel| (clipped at 1)')
    ax.set_xlabel('Control')
    ax.set_ylabel('State')
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    save_plot(fig, "step_07_jacobians.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - TV-LQR Jacobians match finite differences")
        return 0
    else:
        print("  OVERALL: FAIL - Jacobian mismatch detected")
        return 1


if __name__ == "__main__":
    sys.exit(main())