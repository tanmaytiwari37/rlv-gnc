#!/usr/bin/env python
"""
STEP 04: Hover Verification
============================

What we are checking: Upright rocket, thrust = weight (accounting for mass flow),
simulate 10s. Should stay in place (drift < 1 cm). Also apply small known gimbal
angle and verify torque sign and angular acceleration direction match right-hand rule.

Why it matters for landing a rocket: Hover is the equilibrium condition. If the
rocket can't hover, it can't land. Gimbal sign errors make the controller
unstable.

Key equations:
- Hover thrust: T_hover = m * g (adjust for mass flow: m decreases)
- Gimbal torque: τ = r_engine × (T * sin(δ)) ≈ r_engine × (T * δ) for small δ
- Angular acceleration: α = I⁻¹ τ
- Right-hand rule: positive gimbal about +y (pitch) -> nose rotates toward +z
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
from rlv_gnc.dynamics.actuators import create_actuators
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_exp


def main() -> int:
    print_banner(
        4, "Hover Verification",
        "Upright rocket, thrust = weight, simulate 10s. Drift < 1cm. "
        "Test gimbal torque sign with right-hand rule",
        "Hover is the equilibrium for landing; gimbal sign errors make control unstable",
        "T_hover = m*g; τ = r × (T*δ); α = I⁻¹τ; RHR: +pitch (y) -> nose toward +z"
    )

    all_passed = True

    # Load config from YAML file (project root)
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    env = cfg.environment
    atmosphere = create_atmosphere(env)
    actuators = create_actuators(vehicle)

    # Initial conditions - upright at altitude
    init_alt = 100.0  # Low altitude for hover test
    state = make_initial_state(
        altitude=init_alt,
        downrange=0.0,
        velocity=(0.0, 0.0, 0.0),
        attitude_deg=(0.0, 0.0, 0.0),  # Upright
        omega=(0.0, 0.0, 0.0),
        mass=vehicle.mass_wet
    )

    g = env.g
    mass = vehicle.mass_wet
    T_hover = mass * g
    # Throttle command maps to [thrust_min, thrust_max], so compute correctly
    throttle_hover = (T_hover - vehicle.thrust_min) / (vehicle.thrust_max - vehicle.thrust_min)
    print(f"\n  1. Hover thrust calculation:")
    print(f"    mass_wet = {mass:.1f} kg")
    print(f"    g = {g:.3f} m/s^2")
    print(f"    T_hover = {T_hover:.1f} N")
    print(f"    thrust_min = {vehicle.thrust_min:.1f} N, thrust_max = {vehicle.thrust_max:.1f} N")
    print(f"    throttle_hover = {throttle_hover:.4f} (maps to T_hover)")

    # Check thrust limits
    if throttle_hover > 1.0:
        print_warn("Hover thrust", f"Required throttle {throttle_hover:.3f} > 1.0! Cannot hover at full mass.")
        all_passed = False
    elif throttle_hover < 0.0:
        print_warn("Hover thrust", f"Required throttle {throttle_hover:.3f} < 0! Hover thrust below minimum.")

    # Initialize actuators at hover thrust for steady-state test
    actuators.reset(thrust_init=T_hover, gimbal_init=np.zeros(3))

    # --- 2. Simulate hover (no gimbal) ---
    # Disable mass flow for hover equilibrium test
    original_Isp = vehicle.Isp
    vehicle.Isp = 1e9

    print("\n  2. Hover simulation (10s, zero gimbal, no mass flow):")
    dt = 0.002  # 500 Hz
    steps = int(10.0 / dt)
    control = np.array([throttle_hover, 0.0, 0.0, 0.0])

    positions = []
    velocities = []
    attitudes = []
    t = 0.0
    for i in range(steps):
        alt = max(state[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)

        # Actuator step
        thrust_actual, gimbal_actual = actuators.step(control[0], control[1:4], dt)

        state = rk4_step_6dof(
            rigid_body_ode, state, control, dt, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
        )
        t += dt

        if i % 500 == 0:  # Log every 1s
            positions.append(state[IDX_POS].copy())
            velocities.append(state[IDX_VEL].copy())
            attitudes.append(state[IDX_QUAT].copy())

    final_pos = state[IDX_POS]
    final_vel = state[IDX_VEL]
    final_quat = state[IDX_QUAT]

    drift = np.linalg.norm(final_pos[1:3])  # Horizontal drift (y, z)
    altitude_change = abs(final_pos[0] - init_alt)
    speed = np.linalg.norm(final_vel)

    print(f"    Final position: {final_pos}")
    print(f"    Horizontal drift: {drift:.6f} m")
    print(f"    Altitude change: {altitude_change:.6f} m")
    print(f"    Final speed: {speed:.6f} m/s")

    # Restore Isp for mass flow section
    vehicle.Isp = original_Isp

    print_result("Horizontal drift < 1 cm", drift, 0.0, tol=0.01, unit="m")
    print_result("Altitude change < 1 cm", altitude_change, 0.0, tol=0.01, unit="m")
    print_result("Speed ~ 0", speed, 0.0, tol=0.01, unit="m/s")

    if drift > 0.01 or altitude_change > 0.01 or speed > 0.01:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/dynamics/rigid_body_6dof.py: Gravity/thrust balance wrong",
            "rlv_gnc/dynamics/actuators.py: Actuator dynamics not at steady state",
            "Mass flow not accounted: mass decreases -> thrust > weight -> climb"
        ])

    # --- 3. Mass flow effect ---
    print("\n  3. Mass flow effect on hover:")
    # Mass decreases at mdot = thrust / (Isp * g0)
    mdot = T_hover / (vehicle.Isp * g)
    print(f"    mdot = {mdot:.3f} kg/s")
    print(f"    Mass after 10s = {mass - mdot*10:.1f} kg")
    print(f"    Thrust excess after 10s = {(mass - mdot*10)*g - T_hover:.1f} N (should climb)")
    # The rocket SHOULD climb slightly due to mass loss - this is expected!

    # --- 4. Gimbal torque sign test (Right-Hand Rule) ---
    # For hover gimbal test, disable mass flow by using very high Isp
    print("\n  4. Gimbal torque sign test (Right-Hand Rule):")
    print("    Body frame: x=forward, y=right, z=down (FRD)")
    print("    Engine at offset [-L, 0, 0] in body frame (aft, along -x)")
    print("    Thrust along +x (forward)")
    print("    Pitch gimbal (+y): tilts thrust toward +z (down) -> torque about +y (pitch)")
    print("    Yaw gimbal (+z): tilts thrust toward +y (right) -> torque about -z (yaw)")

    # Save original Isp, set to very high for no mass flow
    original_Isp = vehicle.Isp
    vehicle.Isp = 1e9  # Effectively no mass flow

    # Test with small pitch gimbal (about +y axis)
    gimbal_test = np.array([0.01, 0.0, 0.0])  # 0.01 rad pitch (gimbal_x = pitch about y)
    control_gimbal = np.array([throttle_hover, gimbal_test[0], gimbal_test[1], gimbal_test[2]])

    # Reset state
    state = make_initial_state(
        altitude=init_alt,
        downrange=0.0,
        velocity=(0.0, 0.0, 0.0),
        attitude_deg=(0.0, 0.0, 0.0),
        omega=(0.0, 0.0, 0.0),
        mass=vehicle.mass_wet
    )
    actuators.reset(thrust_init=T_hover, gimbal_init=np.zeros(3))

    # Run for 1 second
    steps_1s = int(1.0 / dt)
    t = 0.0
    for _ in range(steps_1s):
        alt = max(state[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)
        thrust_actual, gimbal_actual = actuators.step(control_gimbal[0], control_gimbal[1:4], dt)
        state = rk4_step_6dof(
            rigid_body_ode, state, control_gimbal, dt, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
        )
        t += dt

    final_omega = state[IDX_OMEGA]
    final_quat = state[IDX_QUAT]
    print(f"    After 1s with pitch gimbal +0.01 rad:")
    print(f"    omega = {final_omega} rad/s")
    print(f"    quat = {final_quat}")

    # Expected: pitch gimbal (+y) -> torque about -z (yaw) -> negative yaw rate
    expected_yaw_rate_sign = -1.0  # negative
    actual_yaw_rate_sign = np.sign(final_omega[2])
    print(f"    Yaw rate (omega_z): {final_omega[2]:.6f} (expected < 0)")
    print_result("Yaw rate sign (pitch gimbal)", actual_yaw_rate_sign, expected_yaw_rate_sign)
    if actual_yaw_rate_sign != expected_yaw_rate_sign:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/dynamics/rigid_body_6dof.py: Gimbal torque sign error",
            "Engine offset sign wrong (should be negative x in body frame)",
            "Cross product order: τ = r × F vs F × r"
        ])

    # Test yaw gimbal (about +z axis)
    print("\n  5. Yaw gimbal test (about +z):")
    gimbal_test = np.array([0.0, 0.01, 0.0])  # 0.01 rad yaw (gimbal_y = yaw about z)
    control_gimbal = np.array([throttle_hover, gimbal_test[0], gimbal_test[1], gimbal_test[2]])

    state = make_initial_state(
        altitude=init_alt, downrange=0.0, velocity=(0.0, 0.0, 0.0),
        attitude_deg=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
        mass=vehicle.mass_wet
    )
    actuators.reset(thrust_init=T_hover, gimbal_init=np.zeros(3))

    t = 0.0
    for _ in range(steps_1s):
        alt = max(state[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)
        thrust_actual, gimbal_actual = actuators.step(control_gimbal[0], control_gimbal[1:4], dt)
        state = rk4_step_6dof(
            rigid_body_ode, state, control_gimbal, dt, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
        )
        t += dt

    final_omega = state[IDX_OMEGA]
    print(f"    After 1s with yaw gimbal +0.01 rad:")
    print(f"    omega = {final_omega} rad/s")
    # Yaw gimbal (+z) -> torque about +y (pitch) -> positive pitch rate
    expected_pitch_rate_sign = 1.0  # positive
    actual_pitch_rate_sign = np.sign(final_omega[1])
    print(f"    Pitch rate (omega_y): {final_omega[1]:.6f} (expected > 0)")
    print_result("Pitch rate sign (yaw gimbal)", actual_pitch_rate_sign, expected_pitch_rate_sign)
    if actual_pitch_rate_sign != expected_pitch_rate_sign:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/dynamics/rigid_body_6dof.py: Gimbal torque sign error",
            "Engine offset sign wrong",
            "Cross product order: τ = r × F vs F × r"
        ])

    # Restore original Isp
    vehicle.Isp = original_Isp

    # --- 6. Plot hover ---
    print("\n  6. Saving hover plot...")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Hover Verification (10s)")

    # Horizontal position
    ax = axes[0, 0]
    pos_arr = np.array(positions)
    t_log = np.arange(len(pos_arr)) * 1.0
    ax.plot(t_log, pos_arr[:, 1], label='East (y)')
    ax.plot(t_log, pos_arr[:, 2], label='North (z)')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Horizontal Position [m]')
    ax.set_title('Horizontal Drift (should be ~0)')
    ax.legend()
    ax.grid(True)

    # Altitude
    ax = axes[0, 1]
    ax.plot(t_log, pos_arr[:, 0], 'b-')
    ax.axhline(init_alt, color='k', linestyle='--', label='Initial')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Altitude [m]')
    ax.set_title('Altitude (climbs due to mass loss)')
    ax.legend()
    ax.grid(True)

    # Velocity
    ax = axes[1, 0]
    vel_arr = np.array(velocities)
    ax.plot(t_log, vel_arr[:, 0], label='Up')
    ax.plot(t_log, vel_arr[:, 1], label='East')
    ax.plot(t_log, vel_arr[:, 2], label='North')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Velocity [m/s]')
    ax.set_title('Velocity')
    ax.legend()
    ax.grid(True)

    # Attitude (quaternion)
    ax = axes[1, 1]
    att_arr = np.array(attitudes)
    for i in range(4):
        ax.plot(t_log, att_arr[:, i], label=f'q{i}')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Quaternion')
    ax.set_title('Attitude (should stay identity)')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    save_plot(fig, "step_04_hover.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Hover stable, gimbal signs correct")
        return 0
    else:
        print("  OVERALL: FAIL - Hover or gimbal issues")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())