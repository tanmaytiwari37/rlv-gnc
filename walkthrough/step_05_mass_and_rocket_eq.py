#!/usr/bin/env python
"""
STEP 05: Mass Flow & Rocket Equation
=====================================

What we are checking: Constant full thrust in vacuum with no gravity. Compare
achieved delta-v with the ideal rocket equation: Δv = Isp * g0 * ln(m0/m1).

Why it matters for landing a rocket: Mass flow must be correct for guidance to
plan feasible trajectories. Wrong mdot = wrong mass prediction = wrong thrust
acceleration = crash.

Key equations:
- mdot = thrust / (Isp * g0)
- Rocket equation: Δv = Isp * g0 * ln(m_initial / m_final)
- Numerical: v_final - v_initial should match Δv
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS, G0
)

# Project imports
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, load_config
from rlv_gnc.dynamics.rigid_body_6dof import (
    make_initial_state, rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA, IDX_MASS
)
from rlv_gnc.core.integrator import rk4_step_6dof
from rlv_gnc.dynamics.actuators import create_actuators


def main() -> int:
    print_banner(
        5, "Mass Flow & Rocket Equation",
        "Constant full thrust in vacuum, no gravity. Compare Δv with rocket equation",
        "Wrong mass flow = wrong mass prediction = wrong acceleration = crash",
        "mdot = T/(Isp*g0); Δv = Isp*g0*ln(m0/m1)"
    )

    all_passed = True

    # Load config from YAML file (project root)
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    env = cfg.environment
    # Override: no gravity, no atmosphere
    env.g = 0.0
    atmosphere = None

    actuators = create_actuators(vehicle)

    # Initial state: in space, zero velocity
    state = make_initial_state(
        altitude=100000.0,  # High altitude (vacuum)
        downrange=0.0,
        velocity=(0.0, 0.0, 0.0),
        attitude_deg=(0.0, 0.0, 0.0),
        omega=(0.0, 0.0, 0.0)
    )

    # Full thrust, no gimbal
    control = np.array([1.0, 0.0, 0.0, 0.0])  # Full throttle

    # --- 1. Analytic rocket equation ---
    print("\n  1. Analytic Rocket Equation:")
    m0 = vehicle.mass_wet
    m_dry = vehicle.mass_dry
    Isp = vehicle.Isp
    T_max = vehicle.thrust_max

    mdot_theory = T_max / (Isp * G0)
    print(f"    T_max = {T_max:.1f} N")
    print(f"    Isp = {Isp:.1f} s")
    print(f"    g0 = {G0:.4f} m/s^2")
    print(f"    mdot (theory) = {mdot_theory:.4f} kg/s")
    print(f"    m_wet = {m0:.1f} kg")
    print(f"    m_dry = {m_dry:.1f} kg")

    # Time to burn all propellant
    t_burn = (m0 - m_dry) / mdot_theory
    print(f"    Burn time (theory) = {t_burn:.1f} s")

    # Ideal delta-v
    dv_ideal = Isp * G0 * np.log(m0 / m_dry)
    print(f"    Δv_ideal = {dv_ideal:.1f} m/s")

    # --- 2. Numerical simulation ---
    print("\n  2. Numerical Simulation (vacuum, no gravity, full thrust):")
    dt = 0.002
    # Simulate slightly longer than burn time
    steps = int((t_burn + 1.0) / dt)

    velocities = []
    masses = []
    times = []
    t = 0.0

    for i in range(steps):
        # No atmosphere
        rho = 0.0
        wind = np.zeros(3)

        thrust_actual, gimbal_actual = actuators.step(control[0], control[1:4], dt)
        state = rk4_step_6dof(
            rigid_body_ode, state, control, dt, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
        )
        t += dt

        velocities.append(state[IDX_VEL].copy())
        # Mass is now at index 13 (14-state vector)
        masses.append(state[IDX_MASS])

        if i % 5000 == 0:
            times.append(t)

        # Stop if mass reaches dry mass
        if state[IDX_MASS] <= m_dry:
            break

    v_final = np.linalg.norm(state[IDX_VEL])
    v_initial = 0.0
    dv_achieved = v_final - v_initial

    print(f"    Final velocity = {v_final:.1f} m/s")
    print(f"    Δv_achieved = {dv_achieved:.1f} m/s")
    print(f"    Δv_ideal = {dv_ideal:.1f} m/s")
    print(f"    Error = {dv_achieved - dv_ideal:.1f} m/s ({(dv_achieved - dv_ideal)/dv_ideal*100:.2f}%)")

    print_result("Delta-v matches rocket equation", dv_achieved, dv_ideal, tol=0.01, unit="m/s")
    if abs(dv_achieved - dv_ideal) / dv_ideal > 0.01:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/dynamics/rigid_body_6dof.py: Mass flow computation wrong",
            "rlv_gnc/dynamics/actuators.py: Actuator mass not decreasing correctly",
            "mdot formula: should be thrust / (Isp * g0)"
        ])

    # --- 3. Check mass flow in dynamics ---
    print("\n  3. Dynamics Mass Flow Check:")
    m_final = state[IDX_MASS]
    mdot_actual = (m0 - m_final) / t
    print(f"    Dynamics final mass: {m_final:.1f} kg")
    print(f"    Actual mdot: {mdot_actual:.4f} kg/s")
    print(f"    Theory mdot: {mdot_theory:.4f} kg/s")
    print_result("mdot matches theory", mdot_actual, mdot_theory, tol=0.01, unit="kg/s")

    # --- 4. Thrust vector check ---
    print("\n  4. Thrust Direction Check:")
    print("    Rocket points +x (Up in UEN). Engine at negative z offset.")
    print("    Thrust in body frame: [T, 0, 0] (along +x body)")
    print("    In UEN (upright): body +x = inertial +x (Up)")
    print("    So thrust should accelerate in +x (Up) direction")

    # Check final velocity direction
    vel_final = state[IDX_VEL]
    print(f"    Final velocity vector: {vel_final}")
    print_result("Thrust accelerates +x (Up)", np.sign(vel_final[0]), 1.0)

    # --- 5. Plot ---
    print("\n  5. Saving rocket equation plot...")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Rocket Equation Verification (Vacuum, No Gravity)")

    # Velocity vs time
    ax = axes[0, 0]
    vel_mag = [np.linalg.norm(v) for v in velocities]
    t_arr = np.arange(len(vel_mag)) * dt
    ax.plot(t_arr, vel_mag, 'b-', label='Simulated')
    ax.axhline(dv_ideal, color='r', linestyle='--', label=f'Ideal Δv = {dv_ideal:.0f} m/s')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Speed [m/s]')
    ax.set_title('Speed vs Time')
    ax.legend()
    ax.grid(True)

    # Mass vs time
    ax = axes[0, 1]
    if len(masses) == len(t_arr):
        ax.plot(t_arr, masses, 'g-')
    ax.axhline(m_dry, color='r', linestyle='--', label=f'Dry mass = {m_dry:.0f} kg')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Mass [kg]')
    ax.set_title('Mass vs Time')
    ax.legend()
    ax.grid(True)

    # Acceleration vs time
    ax = axes[1, 0]
    # a = T/m
    accel = [T_max / m if m > 0 else 0 for m in masses[:len(t_arr)]]
    ax.plot(t_arr[:len(accel)], accel, 'r-')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Acceleration [m/s^2]')
    ax.set_title('Acceleration (increases as mass decreases)')
    ax.grid(True)

    # Delta-v error
    ax = axes[1, 1]
    dv_inst = np.gradient(vel_mag, dt)
    ax.plot(t_arr, dv_inst, 'b-', label='Instantaneous dv/dt')
    ax.axhline(T_max / m0, color='g', linestyle='--', label='Initial a')
    ax.axhline(T_max / m_dry, color='r', linestyle='--', label='Final a')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Acceleration [m/s^2]')
    ax.set_title('Acceleration Profile')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    save_plot(fig, "step_05_rocket_eq.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Mass flow and rocket equation match")
        return 0
    else:
        print("  OVERALL: FAIL - Mass flow / rocket equation mismatch")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())