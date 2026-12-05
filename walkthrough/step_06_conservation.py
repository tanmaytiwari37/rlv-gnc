#!/usr/bin/env python
"""
STEP 06: Conservation Laws (Torque-Free Tumbling)
=================================================

What we are checking: Torque-free tumbling (no thrust, no gravity, no drag).
Verify angular momentum (inertial) and rotational energy are conserved.
Check quaternion norm drift.

Why it matters for landing a rocket: Conservation laws are fundamental physics.
Violations indicate integration errors that accumulate over long simulations.

Key equations:
- Angular momentum (inertial): L_I = C_IB * I_B * ω_B = constant
- Rotational energy: E = 0.5 * ω_B^T * I_B * ω_B = constant
- Quaternion norm: |q| = 1 (should stay normalized)
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS
)

# Project imports
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, load_config
from rlv_gnc.dynamics.rigid_body_6dof import (
    make_initial_state, rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA
)
from rlv_gnc.core.integrator import rk4_step_6dof
from rlv_gnc.core.quaternion import quat_to_dcm, quat_normalize


def main() -> int:
    print_banner(
        6, "Conservation Laws (Torque-Free Tumbling)",
        "No thrust, no gravity, no drag. Check L_I, E_rot, |q| conservation",
        "Conservation violations = integration errors that accumulate = wrong attitude",
        "L_I = C_IB * I_B * ω_B (const); E = 0.5*ω^T*I*ω (const); |q| = 1"
    )

    all_passed = True

    # Load config from YAML file (project root)
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    env = cfg.environment
    # Disable gravity and atmosphere
    env.g = 0.0

    # Initial state: tumbling with some angular velocity
    state = make_initial_state(
        altitude=1000.0,
        downrange=0.0,
        velocity=(0.0, 0.0, 0.0),
        attitude_deg=(0.0, 0.0, 0.0),
        omega=(0.1, 0.05, 0.02)  # rad/s tumbling
    )

    control = np.array([0.0, 0.0, 0.0, 0.0])  # No thrust, no gimbal

    # Inertia (wet mass) - diagonal elements [Ixx, Iyy, Izz]
    I_wet = np.array(vehicle.inertia_wet)
    I_dry = np.array(vehicle.inertia_dry)
    # Use wet inertia for this test
    I_B_diag = I_wet
    I_B = np.diag(I_B_diag)  # Full 3x3 inertia matrix

    print(f"\n  Inertia tensor (wet):\n{I_B}")
    print(f"  Initial omega: {state[IDX_OMEGA]} rad/s")

    # --- Initial conserved quantities ---
    q0 = state[IDX_QUAT]
    C_IB_0 = quat_to_dcm(q0)
    omega_0 = state[IDX_OMEGA]

    L_I_0 = C_IB_0 @ I_B @ omega_0
    E_0 = 0.5 * omega_0 @ I_B @ omega_0
    q_norm_0 = np.linalg.norm(q0)

    print(f"\n  Initial conserved quantities:")
    print(f"    L_I = {L_I_0} kg⋅m^2/s")
    print(f"    E = {E_0:.6f} J")
    print(f"    |q| = {q_norm_0:.10f}")

    # --- Simulation ---
    print("\n  2. Torque-free tumbling simulation (100s):")
    dt = 0.002
    steps = int(100.0 / dt)
    t = 0.0

    # Log data
    log_steps = 5000  # Log every 10s
    L_history = []
    E_history = []
    q_norm_history = []
    omega_history = []
    time_history = []

    for i in range(steps):
        rho = 0.0
        wind = np.zeros(3)
        thrust_actual = 0.0
        gimbal_actual = np.zeros(3)

        state = rk4_step_6dof(
            rigid_body_ode, state, control, dt, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
        )
        t += dt

        if i % log_steps == 0:
            q = state[IDX_QUAT]
            omega = state[IDX_OMEGA]
            C_IB = quat_to_dcm(q)
            L_I = C_IB @ I_B @ omega
            E = 0.5 * omega @ I_B @ omega
            q_norm = np.linalg.norm(q)

            L_history.append(L_I)
            E_history.append(E)
            q_norm_history.append(q_norm)
            omega_history.append(omega.copy())
            time_history.append(t)

    # Final values
    q_final = state[IDX_QUAT]
    omega_final = state[IDX_OMEGA]
    C_IB_f = quat_to_dcm(q_final)
    L_I_f = C_IB_f @ I_B @ omega_final
    E_f = 0.5 * omega_final @ I_B @ omega_final
    q_norm_f = np.linalg.norm(q_final)

    print(f"\n  Final values (t={t:.1f}s):")
    print(f"    L_I = {L_I_f}")
    print(f"    E = {E_f:.6f} J")
    print(f"    |q| = {q_norm_f:.10f}")
    print(f"    omega = {omega_final}")

    # --- Check conservation ---
    print("\n  3. Conservation Checks:")

    # Angular momentum (inertial frame)
    L_diff = np.linalg.norm(L_I_f - L_I_0)
    L_rel = L_diff / (np.linalg.norm(L_I_0) + 1e-12)
    print(f"    |ΔL_I| = {L_diff:.3e} (rel={L_rel:.3e})")
    print_result("Angular momentum conserved", L_rel, 0.0, tol=1e-4)
    if L_rel > 1e-4:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/dynamics/rigid_body_6dof.py: Torque computation error",
            "rlv_gnc/core/integrator.py: RK4 not conserving momentum",
            "Inertia tensor not constant in body frame"
        ])

    # Rotational energy
    E_diff = abs(E_f - E_0)
    E_rel = E_diff / (abs(E_0) + 1e-12)
    print(f"    |ΔE| = {E_diff:.3e} (rel={E_rel:.3e})")
    print_result("Rotational energy conserved", E_rel, 0.0, tol=1e-4)
    if E_rel > 1e-4:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/dynamics/rigid_body_6dof.py: Euler equations error",
            "rlv_gnc/core/integrator.py: RK4 energy drift"
        ])

    # Quaternion norm
    q_norm_diff = abs(q_norm_f - 1.0)
    print(f"    |q| drift = {q_norm_diff:.3e}")
    print_result("Quaternion normalized", q_norm_diff, 0.0, tol=1e-10)
    if q_norm_diff > 1e-8:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/core/integrator.py: Quaternion renormalization missing",
            "rlv_gnc/core/quaternion.py: quat_exp or quat_mul not preserving norm"
        ])

    # --- 4. Plot conservation ---
    print("\n  4. Saving conservation plot...")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Conservation Laws: Torque-Free Tumbling (100s)")

    t_arr = np.array(time_history)
    L_arr = np.array(L_history)
    E_arr = np.array(E_history)
    q_norm_arr = np.array(q_norm_history)
    omega_arr = np.array(omega_history)

    # Angular momentum components
    ax = axes[0, 0]
    for i, label in enumerate(['L_x', 'L_y', 'L_z']):
        ax.plot(t_arr, L_arr[:, i], label=label)
    ax.axhline(L_I_0[0], color='C0', linestyle=':', alpha=0.5)
    ax.axhline(L_I_0[1], color='C1', linestyle=':', alpha=0.5)
    ax.axhline(L_I_0[2], color='C2', linestyle=':', alpha=0.5)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('L_I [kg⋅m^2/s]')
    ax.set_title('Angular Momentum (Inertial Frame)')
    ax.legend()
    ax.grid(True)

    # Rotational energy
    ax = axes[0, 1]
    ax.plot(t_arr, E_arr, 'r-', label='E(t)')
    ax.axhline(E_0, color='k', linestyle='--', label=f'E₀ = {E_0:.6f}')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Energy [J]')
    ax.set_title('Rotational Energy')
    ax.legend()
    ax.grid(True)

    # Quaternion norm
    ax = axes[1, 0]
    ax.plot(t_arr, q_norm_arr, 'g-')
    ax.axhline(1.0, color='k', linestyle='--')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('|q|')
    ax.set_title('Quaternion Norm (should stay 1.0)')
    ax.set_ylim(0.9999, 1.0001)
    ax.grid(True)

    # Omega components (body frame)
    ax = axes[1, 1]
    for i, label in enumerate(['ω_x', 'ω_y', 'ω_z']):
        ax.plot(t_arr, omega_arr[:, i], label=label)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('ω_B [rad/s]')
    ax.set_title('Body Angular Velocity (Poinsot motion)')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    save_plot(fig, "step_06_conservation.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Conservation laws satisfied")
        return 0
    else:
        print("  OVERALL: FAIL - Conservation violation detected")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())