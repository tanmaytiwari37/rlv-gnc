#!/usr/bin/env python
"""
STEP 11: MEKF Navigation Filter Test
=====================================

What we are checking: Run the MEKF on a recorded/known trajectory with simulated
IMU, GNSS, and radar measurements. Report position/velocity/attitude errors and
NEES/NIS against chi-square bounds.

Why it matters for landing a rocket: Navigation provides state estimate to
guidance and control. If MEKF is biased or inconsistent, the controller tracks
wrong state and guidance plans from wrong initial condition.

Key equations:
- MEKF: Multiplicative error quaternion q_true = δq ⊗ q_est
- Error state (17): δx = [δr, δv, δθ(MRP), δb_a, δb_g, δm, δmdot]
- IMU propagation: P = F P F^T + Q
- GNSS update: z = [r, v] + noise
- Radar update: z = r_x + noise
- NEES = ε^T P^-1 ε ~ χ²(n)
- NIS = y^T S^-1 y ~ χ²(m)
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS
)

# Project imports
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, SensorConfig, load_config
from rlv_gnc.navigation.mekf import MEKF, MEKFConfig, create_mekf
from rlv_gnc.dynamics.rigid_body_6dof import (
    make_initial_state, rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA
)
from rlv_gnc.core.integrator import rk4_step_6dof
from rlv_gnc.dynamics.atmosphere import create_atmosphere
from rlv_gnc.dynamics.actuators import create_actuators
from rlv_gnc.core.quaternion import quat_to_dcm, quat_error, quat_mul


def main() -> int:
    print_banner(
        11, "MEKF Navigation Filter Test",
        "Run MEKF on known trajectory with simulated sensors. Check errors and NEES/NIS",
        "Navigation feeds guidance/control; biased/inconsistent estimate = wrong trajectory",
        "q_true = δq ⊗ q_est; δx = [δr, δv, δθ(MRP), δb_a, δb_g, δm, δmdot]"
    )

    all_passed = True

    # Load config from YAML file (project root)
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    env = cfg.environment
    sensor_cfg = cfg.sensors
    guidance_cfg = cfg.guidance

    # MEKF config
    mekf_cfg = MEKFConfig(
        accel_noise=sensor_cfg.accel_noise,
        gyro_noise=sensor_cfg.gyro_noise,
        accel_bias_rw=sensor_cfg.accel_bias_rw,
        gyro_bias_rw=sensor_cfg.gyro_bias_rw,
        gnss_pos_noise=sensor_cfg.gnss_pos_noise,
        gnss_vel_noise=sensor_cfg.gnss_vel_noise,
        radar_noise=sensor_cfg.radar_noise,
        imu_rate=sensor_cfg.imu_rate,
        gnss_rate=sensor_cfg.gnss_rate,
        radar_rate=sensor_cfg.radar_rate,
        pos_init_std=10.0,
        vel_init_std=1.0,
        att_init_std=0.01,
        accel_bias_init_std=0.01,
        gyro_bias_init_std=0.001,
        g=env.g,
    )

    mekf = create_mekf(mekf_cfg, vehicle)

    # --- 1. Generate a reference trajectory (use hover then descent) ---
    print("\n  1. Generating reference trajectory with constant descent...")
    sim = cfg.sim
    dt_plant = getattr(sim, 'dt_plant', 0.002)
    dt_nav = 1.0 / sensor_cfg.imu_rate  # 0.01s
    t_final = 30.0

    # Initial state
    init_alt = getattr(sim, 'init_altitude', 1000.0)
    init_downrange = getattr(sim, 'init_downrange', 1000.0)
    init_vel = np.array(getattr(sim, 'init_velocity', [-50.0, 0.0, -10.0]))

    true_state = make_initial_state(
        altitude=init_alt,
        downrange=init_downrange,
        velocity=init_vel,
        attitude_deg=getattr(sim, 'init_attitude_deg', [0.0, 0.0, 0.0]),
        omega=getattr(sim, 'init_omega', [0.0, 0.0, 0.0])
    )

    # Constant control for descent
    control = np.array([0.6, 0.0, 0.0, 0.0])  # 60% throttle

    atmosphere = create_atmosphere(env)
    actuators = create_actuators(vehicle)

    # Simulate true trajectory
    steps = int(t_final / dt_plant)
    true_states = []
    true_times = []

    for i in range(steps):
        t = i * dt_plant
        true_states.append(true_state.copy())
        true_times.append(t)

        alt = max(true_state[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)
        thrust_actual, gimbal_actual = actuators.step(control[0], control[1:4], dt_plant)

        true_state = rk4_step_6dof(
            rigid_body_ode, true_state, control, dt_plant, t=t,
            vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
        )

    true_states = np.array(true_states)  # (N, 13)
    true_times = np.array(true_times)

    print(f"    Simulated {len(true_states)} steps ({t_final}s)")

    # --- 2. Initialize MEKF with noisy initial state ---
    print("\n  2. Initializing MEKF with noisy initial estimate...")
    nav_pos = true_states[0, IDX_POS] + np.random.randn(3) * 10.0
    nav_vel = true_states[0, IDX_VEL] + np.random.randn(3) * 1.0
    nav_quat = true_states[0, IDX_QUAT]
    mekf.initialize(pos=nav_pos, vel=nav_vel, quat=nav_quat, mass=vehicle.mass_wet)

    # --- 3. Run MEKF with simulated measurements ---
    print("\n  3. Running MEKF with simulated IMU/GNSS/Radar...")
    nav_steps = int(t_final / dt_nav)
    nav_states = []
    nees_vals = []
    nis_gnss_vals = []
    nis_radar_vals = []

    nav_state = mekf.get_state()  # 13-state for logging
    nav_states.append(nav_state.copy())

    for i in range(nav_steps):
        t = i * dt_nav
        # Find closest true state
        idx = min(int(t / dt_plant), len(true_states) - 1)
        x_true = true_states[idx]

        # --- IMU measurements ---
        # True specific force in body frame
        q_true = x_true[IDX_QUAT]
        C_IB = quat_to_dcm(q_true)
        g_vec = np.array([-env.g, 0.0, 0.0])

        # True acceleration from dynamics
        alt = max(x_true[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)
        xdot = rigid_body_ode(x_true, control, t, vehicle, env, rho, wind,
                              0.0, np.zeros(3))
        a_I = xdot[IDX_VEL]
        accel_true_B = C_IB.T @ (a_I - g_vec)

        # True angular velocity
        omega_true_B = x_true[IDX_OMEGA]

        # Add noise
        accel_meas = accel_true_B + np.random.randn(3) * sensor_cfg.accel_noise * np.sqrt(sensor_cfg.imu_rate)
        gyro_meas = omega_true_B + np.random.randn(3) * sensor_cfg.gyro_noise * np.sqrt(sensor_cfg.imu_rate)

        # IMU propagation
        mekf.predict_imu(accel_meas, gyro_meas, dt_nav)

        # --- GNSS update (5 Hz) ---
        if i % int(sensor_cfg.imu_rate / sensor_cfg.gnss_rate) == 0:
            pos_meas = x_true[IDX_POS] + np.random.randn(3) * sensor_cfg.gnss_pos_noise
            vel_meas = x_true[IDX_VEL] + np.random.randn(3) * sensor_cfg.gnss_vel_noise
            mekf.update_gnss(pos_meas, vel_meas)

        # --- Radar update (20 Hz) ---
        if i % int(sensor_cfg.imu_rate / sensor_cfg.radar_rate) == 0:
            alt_meas = max(x_true[IDX_POS][0] + np.random.randn() * sensor_cfg.radar_noise, 0.0)
            mekf.update_radar(alt_meas)

        # Log
        nav_state = mekf.get_state()
        nav_states.append(nav_state.copy())

        # NEES (Normalized Estimation Error Squared)
        # True error
        true_pos = x_true[IDX_POS]
        true_vel = x_true[IDX_VEL]
        true_quat = x_true[IDX_QUAT]

        pos_err = nav_state[0:3] - true_pos
        vel_err = nav_state[3:6] - true_vel
        q_err = quat_error(true_quat, nav_state[6:10])
        mrp_err = q_err[1:] / (1 + q_err[0]) if q_err[0] > -0.99 else q_err[1:] * 2

        err_state = np.concatenate([pos_err, vel_err, mrp_err])
        P = mekf.get_covariance()
        # NEES for position+velocity+attitude (9 states)
        if P.shape[0] >= 9:
            nees = err_state[:9] @ np.linalg.inv(P[:9, :9]) @ err_state[:9]
            nees_vals.append(nees)

    nav_states = np.array(nav_states)
    nees_vals = np.array(nees_vals)

    # --- 4. Error statistics ---
    print("\n  4. Estimation Errors (final):")
    final_nav = nav_states[-1]
    final_true = true_states[-1]

    pos_err_final = final_nav[0:3] - final_true[IDX_POS]
    vel_err_final = final_nav[3:6] - final_true[IDX_VEL]
    q_err_final = quat_error(final_true[IDX_QUAT], final_nav[6:10])
    att_err_deg = np.degrees(2 * np.arccos(np.clip(q_err_final[0], -1, 1)))

    print(f"    Position error: {pos_err_final} m (|err|={np.linalg.norm(pos_err_final):.3f})")
    print(f"    Velocity error: {vel_err_final} m/s (|err|={np.linalg.norm(vel_err_final):.3f})")
    print(f"    Attitude error: {att_err_deg:.3f} deg")

    print_result("Position error < 5m", np.linalg.norm(pos_err_final), 0.0, tol=5.0, unit="m")
    print_result("Velocity error < 1m/s", np.linalg.norm(vel_err_final), 0.0, tol=1.0, unit="m/s")
    print_result("Attitude error < 2deg", att_err_deg, 0.0, tol=2.0, unit="deg")

    if np.linalg.norm(pos_err_final) > 5.0 or np.linalg.norm(vel_err_final) > 1.0 or att_err_deg > 2.0:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/navigation/mekf.py: IMU propagation or measurement update error",
            "Sensor noise parameters too large",
            "Initial covariance too small/large",
            "Frame mismatch between true state and MEKF"
        ])

    # --- 5. NEES consistency test ---
    print("\n  5. NEES Consistency Test (χ² bounds):")
    if len(nees_vals) > 0:
        dof = 9  # pos(3) + vel(3) + att(3)
        # 95% confidence interval for χ²(9)
        from scipy import stats
        chi2_low = stats.chi2.ppf(0.025, dof)
        chi2_high = stats.chi2.ppf(0.975, dof)
        nees_mean = np.mean(nees_vals)
        nees_in_bounds = np.sum((nees_vals >= chi2_low) & (nees_vals <= chi2_high)) / len(nees_vals) * 100

        print(f"    NEES mean: {nees_mean:.3f} (expected {dof})")
        print(f"    χ² 95% bounds: [{chi2_low:.2f}, {chi2_high:.2f}]")
        print(f"    % in bounds: {nees_in_bounds:.1f}% (expected 95%)")

        print_result("NEES mean ≈ dof", nees_mean, dof, tol=2.0)
        print_result("NEES 95% in bounds", nees_in_bounds, 95.0, tol=10.0, unit="%")

        if nees_mean > dof + 2 or nees_in_bounds < 85:
            all_passed = False
            print_warn("NEES", "Filter inconsistent (overconfident or underconfident)")

    # --- 6. Plot ---
    print("\n  6. Saving MEKF plots...")
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle("MEKF Navigation Filter Performance")

    nav_t = np.arange(len(nav_states)) * dt_nav
    true_t = true_times

    # Position
    ax = axes[0, 0]
    ax.plot(true_t, true_states[:, IDX_POS, 0], 'k-', label='True', alpha=0.5)
    ax.plot(nav_t, nav_states[:, 0], 'b-', label='Nav')
    ax.set_ylabel('Altitude [m]')
    ax.set_title('Altitude')
    ax.legend()
    ax.grid(True)

    ax = axes[0, 1]
    for i, label in enumerate(['Up', 'East', 'North']):
        ax.plot(true_t, true_states[:, IDX_POS, i], 'k-', alpha=0.3)
        ax.plot(nav_t, nav_states[:, i], label=f'Nav {label}')
    ax.set_ylabel('Position [m]')
    ax.set_title('Position Components')
    ax.legend(ncol=2)
    ax.grid(True)

    # Velocity
    ax = axes[1, 0]
    for i, label in enumerate(['Up', 'East', 'North']):
        ax.plot(true_t, true_states[:, IDX_VEL, i], 'k-', alpha=0.3)
        ax.plot(nav_t, nav_states[:, 3+i], label=f'Nav {label}')
    ax.set_ylabel('Velocity [m/s]')
    ax.set_title('Velocity Components')
    ax.legend(ncol=2)
    ax.grid(True)

    # Position error
    ax = axes[1, 1]
    pos_err = nav_states[:, 0:3] - true_states[:len(nav_states), IDX_POS]
    for i, label in enumerate(['Up', 'East', 'North']):
        ax.plot(nav_t, pos_err[:, i], label=label)
    ax.axhline(0, color='k', linestyle='--')
    ax.set_ylabel('Position Error [m]')
    ax.set_title('Position Estimation Error')
    ax.legend()
    ax.grid(True)

    # Velocity error
    ax = axes[1, 2]
    vel_err = nav_states[:, 3:6] - true_states[:len(nav_states), IDX_VEL]
    for i, label in enumerate(['Up', 'East', 'North']):
        ax.plot(nav_t, vel_err[:, i], label=label)
    ax.axhline(0, color='k', linestyle='--')
    ax.set_ylabel('Velocity Error [m/s]')
    ax.set_title('Velocity Estimation Error')
    ax.legend()
    ax.grid(True)

    # Attitude error
    ax = axes[2, 0]
    att_err = []
    for i in range(len(nav_states)):
        q_err = quat_error(true_states[i, IDX_QUAT], nav_states[i, 6:10])
        att_err.append(np.degrees(2 * np.arccos(np.clip(q_err[0], -1, 1))))
    ax.plot(nav_t, att_err, 'r-')
    ax.set_ylabel('Attitude Error [deg]')
    ax.set_title('Attitude Estimation Error')
    ax.grid(True)

    # NEES
    ax = axes[2, 1]
    if len(nees_vals) > 0:
        ax.plot(nav_t[:len(nees_vals)], nees_vals, 'b-', label='NEES')
        ax.axhline(dof, color='k', linestyle='--', label=f'dof={dof}')
        ax.axhline(chi2_low, color='r', linestyle=':', label='95% bounds')
        ax.axhline(chi2_high, color='r', linestyle=':')
        ax.set_ylabel('NEES')
        ax.set_title('NEES (χ² Consistency)')
        ax.legend()
        ax.grid(True)

    # Covariance trace
    ax = axes[2, 2]
    P_traces = []
    for i in range(min(len(nav_states), 100)):  # Sample
        P = mekf.get_covariance()  # This is final only, would need logging
        P_traces.append(np.trace(P[:9, :9]) if P.shape[0] >= 9 else 0)
    ax.plot(P_traces)
    ax.set_ylabel('Trace(P[:9,:9])')
    ax.set_title('Covariance Trace (sampled)')
    ax.grid(True)

    for ax in axes.flat:
        ax.set_xlabel('Time [s]')

    plt.tight_layout()
    save_plot(fig, "step_11_mekf.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - MEKF estimates accurate and consistent")
        return 0
    else:
        print("  OVERALL: FAIL - MEKF errors or inconsistency")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())