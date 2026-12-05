#!/usr/bin/env python
"""
STEP 10: Controller on SCvX 6-DOF Trajectory (Closed Loop, True State)
=======================================================================

What we are checking: Closed-loop simulation with TRUE state (no MEKF, no replanning)
tracking the SCvX 6-DOF trajectory. Report touchdown speed, tilt, and position
error. This tests the TV-LQR controller independently of SCvX and navigation.

Why it matters for landing a rocket: Isolates controller performance. If controller
can't track a dynamically feasible 6-DOF trajectory with perfect state, the problem
is in control law or dynamics, not guidance/navigation.

Key equations:
- TV-LQR: u = -K(t) * (x - x_ref)
- K from Riccati: P = A^T P A - A^T P B (R + B^T P B)^-1 B^T P A + Q
- Tracking error dynamics: δx' = (A - BK) δx
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS
)

# Project imports
from rlv_gnc.core.config import (VehicleConfig, EnvironmentConfig, ControlConfig,
                                  SimConfig, GuidanceConfig, load_config)
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig, solve_lcvx_3dof
from rlv_gnc.guidance.scvx_6dof import SCvX6DOF, SCvX6DOFConfig
from rlv_gnc.control.tv_lqr import TVLQR, TVLQRConfig, compute_tvlqr_gains
from rlv_gnc.guidance.trajectory import Trajectory
from rlv_gnc.dynamics.rigid_body_6dof import (
    make_initial_state, rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA,
    compute_inertia
)
from rlv_gnc.core.integrator import rk4_step_6dof
from rlv_gnc.dynamics.atmosphere import create_atmosphere
from rlv_gnc.dynamics.actuators import create_actuators
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_conj, quat_between_vectors, quat_error


def main() -> int:
    print_banner(
        10, "Controller on SCvX 6-DOF Trajectory (True State)",
        "Closed loop with TRUE state tracking SCvX 6-DOF trajectory. "
        "No MEKF, no replanning. Tests TV-LQR independently.",
        "Isolates controller: if it can't track feasible reference, problem is control/dynamics",
        "TV-LQR: u = -K(t)(x - x_ref); K from Riccati backward pass"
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
    guidance_cfg = cfg.guidance

    # --- 1. Get LCvX trajectory for SCvX warm start ---
    print("\n  1. Generating LCvX 3-DOF warm start trajectory...")
    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=30,
        max_iters=15,
        trust_region_initial=1.0,
        trust_region_min=0.01,
        virtual_control_weight=1e3,
        glide_slope_angle_deg=70.0,
        max_tilt_deg=30.0,
        solver="CLARABEL",
        verbose=False,
    )

    init_alt = 200.0
    init_downrange = 50.0
    init_vel = np.array([-10.0, 0.0, 0.0])

    # UEN frame: x=Up (altitude), y=East (crossrange), z=North (downrange)
    r0 = np.array([init_alt, 0.0, init_downrange])
    v0 = init_vel
    m0 = vehicle.mass_wet

    # Target state (landing pad)
    r_target = np.array([0.0, 0.0, 0.0])
    v_target = np.array([0.0, 0.0, 0.0])

    # Estimate time-to-go
    t_go_est = 40.0  # seconds

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    lcvx_result = lcvx.solve(r0, v0, m0, r_target, v_target, t_go_est)

    if not lcvx_result.get("success", False):
        print("  LCvX failed! Cannot generate warm start for SCvX.")
        print_fail_causes([
            "Step 8 LCvX failed - fix that first",
            "Check configs/vehicle.yaml initial conditions vs constraints"
        ])
        return 1

    print(f"    LCvX success: tf={lcvx_result.get('time_nodes', [0])[-1]:.1f}s, fuel={lcvx_result['fuel_used']:.1f}kg")

    # --- 2. Solve SCvX 6-DOF (1 iteration like debug_longer.py for smoother reference) ---
    print("\n  2. Solving SCvX 6-DOF (1 iteration for smoother reference like debug_longer.py)...")
    scvx_cfg = SCvX6DOFConfig(
        N_nodes=50,
        max_iters=1,  # Single iteration for smoother reference
        trust_region_pos_vel=100.0,
        trust_region_att_omega=1.0,
        trust_region_shrink=0.95,
        trust_region_grow=1.0,
        glide_slope_angle_deg=getattr(guidance_cfg, 'glide_slope_angle_deg', 70.0),
        max_tilt_deg=getattr(guidance_cfg, 'max_tilt_deg', 30.0),
        max_omega_deg_s=getattr(guidance_cfg, 'max_omega_deg_s', 20.0),
        virtual_control_weight=1e6,  # Match debug_longer.py
        thrust_smooth_weight=10.0,
        converge_tol=1e-4,
        solver="CLARABEL",
        verbose=False,
        # No crossrange constraint - match debug_longer.py exactly
    )

    q_target = np.array([1.0, 0.0, 0.0, 0.0])
    omega_target = np.array([0.0, 0.0, 0.0])

    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    omega0 = np.array([0.0, 0.0, 0.0])

    scvx = SCvX6DOF(scvx_cfg, vehicle, env, guidance_cfg)
    scvx_result = scvx.solve(
        r0, v0, q0, omega0, m0,
        r_target, v_target, q_target, omega_target,
        t_go_est,
        lcvx_result=lcvx_result
    )

    if not scvx_result.get("success", False):
        print("  SCvX 6-DOF failed! Cannot test controller without feasible reference.")
        print_fail_causes([
            "SCvX 6-DOF failed - check linearization or trust region settings",
            "Virtual control weight may need adjustment"
        ])
        return 1

    print(f"    SCvX 6-DOF success: iterations={len(scvx_result.get('iterations', []))}")

    # --- 3. Use fully converged SCvX 6-DOF trajectory as TV-LQR reference ---
    # The fully converged SCvX (10 iterations) has proper thrust vector that matches
    # the attitude dynamics. Compute gimbal from thrust vector and attitude.
    print("\n  3. Using fully converged SCvX 6-DOF trajectory as TV-LQR reference...")

    # Convert SCvX 10-iteration result to Trajectory
    t_scvx = scvx_result['time_nodes']
    pos_scvx = scvx_result['position']
    vel_scvx = scvx_result['velocity']
    quat_scvx = scvx_result['quaternion']
    omega_scvx = scvx_result['omega']
    thrust_scvx = scvx_result['thrust']      # (3, N-1) thrust vector in inertial frame
    thrust_mag_scvx = scvx_result['thrust_mag']  # (N-1,) thrust magnitude
    mass_scvx = scvx_result['mass']
    N = len(t_scvx)

    # Compute gimbal from SCvX thrust vector and attitude
    # Thrust in body frame: T_body = C_BI @ T_I
    # For small angles: gimbal_x ≈ -T_body_y / T_body_x, gimbal_y ≈ T_body_z / T_body_x
    from rlv_gnc.core.quaternion import quat_to_dcm
    gimbal_scvx = np.zeros((3, N))
    for i in range(N-1):
        q = quat_scvx[:, i]
        C_BI = quat_to_dcm(q).T  # Inertial to body
        T_I = thrust_scvx[:, i]
        T_body = C_BI @ T_I
        T_mag = thrust_mag_scvx[i]
        if T_mag > 1e-6:
            gimbal_scvx[0, i] = -T_body[1] / T_mag  # gimbal_x (yaw)
            gimbal_scvx[1, i] =  T_body[2] / T_mag  # gimbal_y (pitch)
    # Last point
    gimbal_scvx[:, -1] = gimbal_scvx[:, -2]

    thrust_mag_padded = np.append(thrust_mag_scvx, thrust_mag_scvx[-1])

    traj_6dof = Trajectory(t_scvx, pos_scvx, vel_scvx, quat_scvx, omega_scvx,
                           thrust_mag_padded, gimbal_scvx, mass_scvx)

    # Debug: print reference trajectory
    print("\n  Reference trajectory check:")
    print(f"    t range: {t_scvx[0]:.1f} to {t_scvx[-1]:.1f}s")
    print(f"    pos start: {pos_scvx[:, 0]}, end: {pos_scvx[:, -1]}")
    print(f"    vel start: {vel_scvx[:, 0]}, end: {vel_scvx[:, -1]}")
    print(f"    thrust_mag start: {thrust_mag_padded[0]:.1f}, end: {thrust_mag_padded[-1]:.1f}")
    print(f"    gimbal max: {np.max(np.abs(gimbal_scvx)):.3f} rad")
    print(f"    quat start: {quat_scvx[:, 0]}, end: {quat_scvx[:, -1]}")

    # Check tilt profile
    from rlv_gnc.core.quaternion import quat_to_dcm
    for i in range(0, N, max(1, N//10)):
        q = quat_scvx[:, i]
        C_IB = quat_to_dcm(q)
        x_body_I = C_IB[:, 0]
        tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))
        print(f"    t={t_scvx[i]:.1f}s: tilt={tilt:.1f} deg, thrust={thrust_mag_padded[i]:.0f}N")

    # --- 4. Compute TV-LQR gains ---
    print("\n  4. Computing TV-LQR gains...")
    # Cascaded TV-LQR: Outer loop (position/velocity) + Inner loop (q_ref tracking PD)
    # Low gains to prevent gimbal saturation: Q_pos=0.1, Q_vel=0.05, terminal_cost_boost=1.0
    tvlqr_cfg = TVLQRConfig(
        Q_pos=0.1,
        Q_vel=0.05,
        Kp_gimbal=20.0, Kd_gimbal=5.0,
        R_thrust=0.01, R_thrust_vec=0.1,
        control_rate=control_cfg.control_rate,
        terminal_cost_boost=1.0,
    )
    tvlqr = TVLQR(tvlqr_cfg, vehicle, control_cfg, sim_cfg)
    gains = tvlqr.compute_gains(traj_6dof)
    print(f"    Computed {len(gains)} gain matrices (outer loop: 3x6)")

    # --- 5. Closed-loop simulation with TRUE state ---
    print("\n  5. Closed-loop simulation (TRUE state, 500 Hz plant, 50 Hz control):")
    dt_plant = sim_cfg.dt_plant
    dt_control = sim_cfg.dt_control
    control_steps_per_plant = int(dt_control / dt_plant)
    t_final = sim_cfg.t_final

    # Initial state - use reference trajectory's initial attitude (from LCvX thrust direction)
    init_quat = traj_6dof.interpolate(0.0).q_IB
    init_omega = traj_6dof.interpolate(0.0).omega_B
    state = make_initial_state(
        altitude=init_alt,
        downrange=init_downrange,
        velocity=init_vel,
        attitude_deg=[0.0, 0.0, 0.0],
        omega=init_omega
    )
    # Override quaternion with reference trajectory initial attitude
    state[IDX_QUAT] = init_quat

    atmosphere = create_atmosphere(env)
    actuators = create_actuators(vehicle)
    # Initialize actuators to reference trajectory initial values
    ref_point_0 = traj_6dof.interpolate(0.0)
    thrust_cmd_0 = (ref_point_0.thrust - vehicle.thrust_min) / (vehicle.thrust_max - vehicle.thrust_min)
    actuators.reset(thrust_init=ref_point_0.thrust, gimbal_init=ref_point_0.gimbal)

    # Logging
    log_steps = int(1.0 / dt_plant)  # Log every 1s
    positions = []
    velocities = []
    attitudes = []
    thrust_cmds = []
    gimbal_cmds = []
    thrust_actuals = []
    times = []

    t = 0.0
    plant_step = 0
    thrust_cmd = thrust_cmd_0
    gimbal_cmd = np.zeros(3)
    ctrl_step = 0

    while t < t_final and state[IDX_POS][0] > 1.0:
        # Control update
        if plant_step % control_steps_per_plant == 0:
            # Compute control using true state (nav_state = true state for this test)
            thrust_cmd, gimbal_cmd = tvlqr.compute_control(state, t, state)

            # Debug: print first 10 control steps
            if ctrl_step < 10:
                ref_point = traj_6dof.interpolate(t)
                r_err = state[IDX_POS] - ref_point.r_I
                v_err = state[IDX_VEL] - ref_point.v_I
                C_IB = quat_to_dcm(state[IDX_QUAT])
                x_body_I = C_IB[:, 0]
                tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))

                # Outer loop debug
                idx = int(t * tvlqr.config.control_rate)
                idx = min(idx, len(gains) - 1)
                K = gains[idx]
                x_err = np.concatenate([r_err, v_err])
                a_cmd_correction = -K @ x_err

                C_IB_ref = ref_point.C_IB()
                thrust_vec_ref_I = C_IB_ref @ np.array([ref_point.thrust, 0.0, 0.0])
                thrust_accel_ref_I = thrust_vec_ref_I / ref_point.mass
                g_vec = np.array([-9.81, 0.0, 0.0])
                a_ref_I = thrust_accel_ref_I + g_vec
                a_des_I = a_ref_I + a_cmd_correction

                # Inner loop debug (q_des tracking)
                thrust_accel_des_I = a_des_I - g_vec
                thrust_accel_mag = np.linalg.norm(thrust_accel_des_I)
                thrust_dir_des_I = thrust_accel_des_I / thrust_accel_mag
                x_body_B = np.array([1.0, 0.0, 0.0])
                q_des = quat_between_vectors(x_body_B, thrust_dir_des_I)
                q_curr = state[IDX_QUAT]
                q_err = quat_mul(quat_conj(q_curr), q_des)
                if q_err[0] < 0:
                    q_err = -q_err
                att_err_body = 2.0 * q_err[1:]
                omega_curr = state[IDX_OMEGA]
                omega_des = np.zeros(3)  # Desired omega = 0 for stabilization
                omega_err_body = omega_des - omega_curr

                # Feedforward/feedback gimbal (q_des tracking architecture)
                gimbal_fb_y = tvlqr.Kp_gimbal * att_err_body[1] + tvlqr.Kd_gimbal * omega_err_body[1]
                gimbal_fb_x = -(tvlqr.Kp_gimbal * att_err_body[2] + tvlqr.Kd_gimbal * omega_err_body[2])

                print(f"  ctrl t={t:.3f}s: pos_err={r_err} vel_err={v_err}")
                print(f"    a_cmd_corr={a_cmd_correction} a_des_I={a_des_I}")
                print(f"    att_err={np.degrees(att_err_body)} omega_err={np.degrees(omega_err_body)}")
                print(f"    gimbal_fb=[{np.degrees(gimbal_fb_x):.1f}, {np.degrees(gimbal_fb_y):.1f}]")
                print(f"    tilt={tilt:.1f}deg thrust={thrust_cmd*(vehicle.thrust_max-vehicle.thrust_min)+vehicle.thrust_min:.0f}N gimbal={np.degrees(gimbal_cmd)}")
            ctrl_step += 1

        # Plant step
        alt = max(state[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)

        thrust_actual, gimbal_actual = actuators.step(thrust_cmd, gimbal_cmd, dt_plant)

        control_input = np.array([thrust_cmd, gimbal_cmd[0], gimbal_cmd[1], gimbal_cmd[2]])
        state = rk4_step_6dof(
            rigid_body_ode, state, control_input, dt_plant, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
        )

        t += dt_plant
        plant_step += 1

        # Log
        if plant_step % log_steps == 0:
            positions.append(state[IDX_POS].copy())
            velocities.append(state[IDX_VEL].copy())
            attitudes.append(state[IDX_QUAT].copy())
            thrust_cmds.append(thrust_cmd)
            gimbal_cmds.append(gimbal_cmd.copy())
            thrust_actuals.append(thrust_actual)
            times.append(t)

    # --- 6. Results ---
    print("\n  6. Touchdown Metrics:")
    final_pos = state[IDX_POS]
    final_vel = state[IDX_VEL]
    final_quat = state[IDX_QUAT]

    # Tilt
    C_IB = quat_to_dcm(final_quat)
    x_body_I = C_IB[:, 0]
    tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))

    downrange = np.sqrt(final_pos[1]**2 + final_pos[2]**2)
    speed = np.linalg.norm(final_vel)

    print(f"    Final position: {final_pos} m")
    print(f"    Final velocity: {final_vel} m/s")
    print(f"    Speed: {speed:.2f} m/s")
    print(f"    Downrange error: {downrange:.2f} m")
    print(f"    Tilt from vertical: {tilt:.2f} deg")

    # Success criteria for landing
    print_result("Touchdown speed < 5 m/s", speed, 0.0, tol=5.0, unit="m/s")
    print_result("Downrange error < 10 m", downrange, 0.0, tol=10.0, unit="m")
    print_result("Tilt < 5 deg", tilt, 0.0, tol=5.0, unit="deg")

    if speed > 5.0 or downrange > 10.0 or tilt > 5.0:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/control/tv_lqr.py: Gain computation or control law error",
            "Reference trajectory conversion from SCvX to TV-LQR incorrect",
            "TV-LQR cost weights (Q/R) need tuning for this vehicle",
            "Control rate (50 Hz) too slow for dynamics"
        ])

    # --- 7. Plot ---
    print("\n  7. Saving controller tracking plot...")
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle("TV-LQR Tracking SCvX 6-DOF Trajectory (True State)")

    times = np.array(times)
    positions = np.array(positions)
    velocities = np.array(velocities)
    attitudes = np.array(attitudes)
    thrust_cmds = np.array(thrust_cmds)
    gimbal_cmds = np.array(gimbal_cmds)
    thrust_actuals = np.array(thrust_actuals)

    # Reference
    ref_pos = np.array([traj_6dof.interpolate(t).r_I for t in times])
    ref_vel = np.array([traj_6dof.interpolate(t).v_I for t in times])
    ref_thrust = np.array([traj_6dof.interpolate(t).thrust for t in times])

    # Altitude
    ax = axes[0, 0]
    ax.plot(times, positions[:, 0], 'b-', label='Actual')
    ax.plot(times, ref_pos[:, 0], 'r--', label='Reference')
    ax.set_ylabel('Altitude [m]')
    ax.set_title('Altitude')
    ax.legend()
    ax.grid(True)

    # Downrange
    ax = axes[0, 1]
    dr_actual = np.sqrt(positions[:, 1]**2 + positions[:, 2]**2)
    dr_ref = np.sqrt(ref_pos[:, 1]**2 + ref_pos[:, 2]**2)
    ax.plot(times, dr_actual, 'b-', label='Actual')
    ax.plot(times, dr_ref, 'r--', label='Reference')
    ax.set_ylabel('Downrange [m]')
    ax.set_title('Downrange')
    ax.legend()
    ax.grid(True)

    # Velocity
    ax = axes[0, 2]
    for i, label in enumerate(['Up', 'East', 'North']):
        ax.plot(times, velocities[:, i], label=f'Act {label}')
        ax.plot(times, ref_vel[:, i], '--', label=f'Ref {label}')
    ax.set_ylabel('Velocity [m/s]')
    ax.set_title('Velocity Components')
    ax.legend(ncol=2)
    ax.grid(True)

    # Thrust
    ax = axes[1, 0]
    ax.plot(times, thrust_cmds * vehicle.thrust_max / 1000, 'b-', label='Cmd [kN]')
    ax.plot(times, thrust_actuals / 1000, 'g-', label='Actual [kN]')
    ax.plot(times, ref_thrust / 1000, 'r--', label='Ref [kN]')
    ax.set_ylabel('Thrust [kN]')
    ax.set_title('Thrust')
    ax.legend()
    ax.grid(True)

    # Gimbal
    ax = axes[1, 1]
    for i, label in enumerate(['Pitch', 'Yaw', 'Roll']):
        ax.plot(times, np.degrees(gimbal_cmds[:, i]), label=f'Cmd {label}')
    ax.set_ylabel('Gimbal [deg]')
    ax.set_title('Gimbal Commands')
    ax.legend()
    ax.grid(True)

    # Tilt
    ax = axes[1, 2]
    tilt_hist = []
    for q in attitudes:
        C = quat_to_dcm(q)
        tilt_hist.append(np.degrees(np.arccos(np.clip(C[0, 0], -1, 1))))
    ax.plot(times, tilt_hist, 'b-')
    ax.axhline(5, color='r', linestyle=':', label='5 deg target')
    ax.set_ylabel('Tilt [deg]')
    ax.set_title('Tilt from Vertical')
    ax.legend()
    ax.grid(True)

    # Position error
    ax = axes[2, 0]
    pos_err = np.linalg.norm(positions - ref_pos, axis=1)
    ax.plot(times, pos_err, 'r-')
    ax.set_ylabel('Position Error [m]')
    ax.set_title('Position Tracking Error')
    ax.grid(True)

    # Velocity error
    ax = axes[2, 1]
    vel_err = np.linalg.norm(velocities - ref_vel, axis=1)
    ax.plot(times, vel_err, 'r-')
    ax.set_ylabel('Velocity Error [m/s]')
    ax.set_title('Velocity Tracking Error')
    ax.grid(True)

    # Mass
    ax = axes[2, 2]
    mass_ref = np.array([traj_6dof.interpolate(t).mass for t in times])
    ax.plot(times, mass_ref, 'm-', label='Reference')
    ax.set_ylabel('Mass [kg]')
    ax.set_title('Mass (Reference)')
    ax.grid(True)

    for ax in axes.flat:
        ax.set_xlabel('Time [s]')

    plt.tight_layout()
    save_plot(fig, "step_10_controller_scvx.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Controller tracks SCvX 6-DOF trajectory well")
        return 0
    else:
        print("  OVERALL: FAIL - Controller cannot track reference")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())