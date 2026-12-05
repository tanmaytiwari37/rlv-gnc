#!/usr/bin/env python
"""
STEP 03: Free-Fall Dynamics Verification
=========================================

What we are checking: Simulate free fall (engine off) for 10 seconds and compare
position/velocity against analytic solutions - first without drag, then with
the exponential atmosphere model.

Why it matters for landing a rocket: If the basic dynamics are wrong, nothing
else works. Free fall is the simplest test - gravity only, then gravity + drag.

Key equations:
- No drag: z(t) = z0 + v0*t - 0.5*g*t^2, v(t) = v0 - g*t
- With drag: m*dv/dt = -m*g - 0.5*rho*Cd*A*v*|v|, rho = rho0*exp(-z/H)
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
from rlv_gnc.dynamics.atmosphere import create_atmosphere


def main() -> int:
    print_banner(
        3, "Free-Fall Dynamics Verification",
        "Simulate free fall (engine off) for 10s, compare with analytic solutions",
        "If basic dynamics are wrong, guidance/control/navigation all fail",
        "No drag: z = z0 + v0*t - 0.5*g*t^2; With drag: m*dv/dt = -m*g - 0.5*rho*Cd*A*v*|v|"
    )

    all_passed = True

    cfg = load_config("configs/vehicle.yaml")
    vehicle = cfg.vehicle
    env = cfg.environment
    atmosphere = create_atmosphere(env)

    # Initial conditions from config
    sim = cfg.sim
    init_alt = getattr(sim, 'init_altitude', 1000.0)
    init_downrange = getattr(sim, 'init_downrange', 1000.0)
    init_vel = np.array(getattr(sim, 'init_velocity', [-50.0, 0.0, -10.0]))
    init_att = np.array(getattr(sim, 'init_attitude_deg', [0.0, 0.0, 0.0]))
    init_omega = np.array(getattr(sim, 'init_omega', [0.0, 0.0, 0.0]))

    state = make_initial_state(
        altitude=init_alt,
        downrange=init_downrange,
        velocity=init_vel,
        attitude_deg=init_att,
        omega=init_omega
    )

    # Control: zero throttle, zero gimbal
    control = np.array([0.0, 0.0, 0.0, 0.0])

    # --- 1. No-drag analytic ---
    print("\n  1. No-Drag Analytic Solution (10s free fall):")
    g = env.g
    t_final = 10.0
    dt = 0.01  # coarse for analytic comparison
    steps = int(t_final / dt)

    # Analytic
    z_analytic = init_alt + init_vel[0]*t_final - 0.5*g*t_final**2
    v_analytic = init_vel[0] - g*t_final
    print(f"    z(10s) = {z_analytic:.2f} m")
    print(f"    v(10s) = {v_analytic:.2f} m/s")

    # --- 2. Numerical simulation without drag (rho=0) ---
    print("\n  2. Numerical Simulation (no drag, rho=0):")
    state_nodrag = state.copy()
    t = 0.0
    for _ in range(steps):
        rho = 0.0  # No atmosphere
        wind = np.zeros(3)
        state_nodrag = rk4_step_6dof(
            rigid_body_ode, state_nodrag, control, dt, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=0.0, gimbal_actual=np.zeros(3)
        )
        t += dt

    z_num = state_nodrag[IDX_POS][0]
    v_num = state_nodrag[IDX_VEL][0]
    print(f"    z_num(10s) = {z_num:.2f} m")
    print(f"    v_num(10s) = {v_num:.2f} m/s")

    print_result("Position (no drag)", z_num, z_analytic, tol=1e-2, unit="m")
    print_result("Velocity (no drag)", v_num, v_analytic, tol=1e-2, unit="m/s")
    if abs(z_num - z_analytic) > 0.1 or abs(v_num - v_analytic) > 0.1:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/dynamics/rigid_body_6dof.py: rigid_body_ode gravity sign wrong",
            "rlv_gnc/core/integrator.py: RK4 integration error",
            "Frame convention: gravity should be -g in UEN x (Up)"
        ])

    # --- 3. Numerical simulation WITH drag ---
    print("\n  3. Numerical Simulation (with exponential atmosphere):")
    state_drag = state.copy()
    t = 0.0
    altitudes = []
    velocities = []
    times = []
    for _ in range(steps):
        alt = max(state_drag[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)
        state_drag = rk4_step_6dof(
            rigid_body_ode, state_drag, control, dt, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=0.0, gimbal_actual=np.zeros(3)
        )
        t += dt
        altitudes.append(state_drag[IDX_POS][0])
        velocities.append(state_drag[IDX_VEL][0])
        times.append(t)

    z_drag = altitudes[-1]
    v_drag = velocities[-1]
    print(f"    z_drag(10s) = {z_drag:.2f} m")
    print(f"    v_drag(10s) = {v_drag:.2f} m/s")
    print(f"    Drag reduced impact speed by {v_analytic - v_drag:.2f} m/s")

    # With drag, should be slower (less negative velocity magnitude)
    # Terminal velocity check
    rho_sl = atmosphere.get_density(0.0)
    CdA = vehicle.S_ref * vehicle.C_A[0]  # approximate
    m = vehicle.mass_wet
    v_term = np.sqrt(2 * m * g / (rho_sl * CdA)) if CdA > 0 else 0
    print(f"    Sea-level terminal velocity (est): {v_term:.1f} m/s")

    # --- 4. Compare with plant step (500 Hz) ---
    print("\n  4. Full Plant Step Simulation (500 Hz, 10s):")
    dt_plant = getattr(cfg.sim, 'dt_plant', 0.002)
    steps_plant = int(t_final / dt_plant)
    state_plant = state.copy()
    t = 0.0
    for _ in range(steps_plant):
        alt = max(state_plant[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)
        state_plant = rk4_step_6dof(
            rigid_body_ode, state_plant, control, dt_plant, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=0.0, gimbal_actual=np.zeros(3)
        )
        t += dt_plant

    z_plant = state_plant[IDX_POS][0]
    v_plant = state_plant[IDX_VEL][0]
    print(f"    z_plant(10s) = {z_plant:.2f} m")
    print(f"    v_plant(10s) = {v_plant:.2f} m/s")
    print_result("500Hz vs 100Hz position", z_plant, z_drag, tol=0.5, unit="m")
    print_result("500Hz vs 100Hz velocity", v_plant, v_drag, tol=0.5, unit="m/s")

    # --- 5. Plot trajectories ---
    print("\n  5. Saving free-fall trajectory plot...")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Free-Fall Verification (10s)")

    # Altitude vs time
    ax = axes[0, 0]
    t_arr = np.array(times)
    z_analytic_arr = init_alt + init_vel[0]*t_arr - 0.5*g*t_arr**2
    ax.plot(t_arr, z_analytic_arr, 'k--', label='Analytic (no drag)')
    ax.plot(t_arr, altitudes, 'b-', label='Numeric (with drag)')
    ax.axhline(0, color='r', linestyle=':', label='Ground')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Altitude [m]')
    ax.set_title('Altitude vs Time')
    ax.legend()
    ax.grid(True)

    # Velocity vs time
    ax = axes[0, 1]
    v_analytic_arr = init_vel[0] - g*t_arr
    ax.plot(t_arr, v_analytic_arr, 'k--', label='Analytic (no drag)')
    ax.plot(t_arr, velocities, 'b-', label='Numeric (with drag)')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Vertical Velocity [m/s]')
    ax.set_title('Velocity vs Time')
    ax.legend()
    ax.grid(True)

    # Drag force vs time
    ax = axes[1, 0]
    drag_forces = []
    for i, alt in enumerate(altitudes):
        rho = atmosphere.get_density(max(alt, 0))
        v = velocities[i]
        CdA = vehicle.S_ref * vehicle.C_A[0]
        drag = 0.5 * rho * CdA * v * abs(v)
        drag_forces.append(drag)
    ax.plot(t_arr, drag_forces, 'r-')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Drag Force [N]')
    ax.set_title('Drag Force vs Time')
    ax.grid(True)

    # Phase portrait
    ax = axes[1, 1]
    ax.plot(altitudes, velocities, 'b-')
    ax.plot(z_analytic_arr, v_analytic_arr, 'k--', label='No drag')
    ax.set_xlabel('Altitude [m]')
    ax.set_ylabel('Velocity [m/s]')
    ax.set_title('Phase Portrait')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    save_plot(fig, "step_03_free_fall.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Free-fall dynamics match analytic")
        return 0
    else:
        print("  OVERALL: FAIL - Free-fall dynamics mismatch")
        return 1


# Need matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())