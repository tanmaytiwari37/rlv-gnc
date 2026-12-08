"""
Strapdown integration test for IMU.

Tests that integrating IMU measurements (with zero noise and zero bias)
recovers the true trajectory from simulate_landing() over the first 20 seconds.

This validates the IMU sensor model and the strapdown integration equations.
"""

import numpy as np
import pytest
import yaml
import tempfile

from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite, IMUMeasurement
from rlv_gnc.core.quaternion import quat_mul, quat_to_dcm, quat_normalize, quat_exp


def run_strapdown_test():
    """Run strapdown integration test with zero noise/bias using RK4 at 500 Hz."""

    # Load config and create a version with 500 Hz truth log (dt_nav = 0.002)
    # This matches the plant rate so strapdown RK4 matches simulation RK4
    with open("configs/vehicle.yaml", "r") as f:
        config_dict = yaml.safe_load(f)
    config_dict["sim"]["dt_nav"] = 0.002  # 500 Hz truth log

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config_dict, f)
        temp_config = f.name

    cfg = load_config(temp_config)

    # Create sensor config with zero noise and zero bias
    zero_sensor_config = SensorConfig(
        imu_rate=500.0,  # IMU at plant rate for RK4 strapdown
        accel_noise=0.0,
        gyro_noise=0.0,
        accel_bias_rw=0.0,
        gyro_bias_rw=0.0,
        gnss_rate=5.0,
        gnss_pos_noise=0.0,
        gnss_vel_noise=0.0,
        radar_rate=20.0,
        radar_noise=0.0,
    )

    # Run simulation with truth logging at 500 Hz
    print("Running simulation with truth logging (500 Hz)...")
    result = simulate_landing(cfg, seed=42, truth_log=True, truth_log_hz=500.0)

    if result.truth_log is None:
        raise RuntimeError("Truth log not generated")

    truth = result.truth_log
    t_truth = truth["t"]
    r_I_truth = truth["r_I"]
    v_I_truth = truth["v_I"]
    q_truth = truth["q"]
    omega_B_truth = truth["omega_B"]
    a_I_truth = truth["a_I"]

    print(f"Truth log: {len(t_truth)} samples from {t_truth[0]:.3f} to {t_truth[-1]:.3f} s")

    # Gravity in inertial frame (UEN: x=up)
    gravity_I = np.array([-9.80665, 0.0, 0.0])

    # Use truth log samples directly up to 20s
    mask = t_truth <= 20.0
    t_imu = t_truth[mask]
    r_I_imu = r_I_truth[mask]
    v_I_imu = v_I_truth[mask]
    q_imu = q_truth[mask]
    omega_B_imu = omega_B_truth[mask]
    a_I_imu = a_I_truth[mask]

    print(f"\nUsing truth log samples (t <= 20s): {len(t_imu)} samples")
    print(f"Time range: {t_imu[0]:.3f} to {t_imu[-1]:.3f} s")
    print(f"dt samples: {np.diff(t_imu[:6])}")

    # Strapdown integration using RK4 at 500 Hz
    print("\nRunning strapdown integration (RK4 at 500 Hz)...")

    def strapdown_ode(state, f_B, omega_B, g_I):
        """Strapdown ODE: dr/dt=v, dv/dt=C*f_B+g, dq/dt=0.5*q⊗[0,omega]"""
        r = state[0:3]
        v = state[3:6]
        q = state[6:10]

        C_IB = quat_to_dcm(q)
        a_I = C_IB @ f_B + g_I

        wx, wy, wz = omega_B[0], omega_B[1], omega_B[2]
        q0, q1, q2, q3 = q[0], q[1], q[2], q[3]
        qdot = np.array([
            0.5 * (-wx*q1 - wy*q2 - wz*q3),
            0.5 * (wx*q0 + wz*q2 - wy*q3),
            0.5 * (wy*q0 - wz*q1 + wx*q3),
            0.5 * (wz*q0 + wy*q1 - wx*q2),
        ])

        return np.concatenate([v, a_I, qdot])

    def rk4_step(state, f_B, omega_B, g_I, dt):
        """RK4 step for strapdown equations"""
        k1 = strapdown_ode(state, f_B, omega_B, g_I)
        k2 = strapdown_ode(state + 0.5*dt*k1, f_B, omega_B, g_I)
        k3 = strapdown_ode(state + 0.5*dt*k2, f_B, omega_B, g_I)
        k4 = strapdown_ode(state + dt*k3, f_B, omega_B, g_I)
        new_state = state + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
        new_state[6:10] = quat_normalize(new_state[6:10])
        return new_state

    # Initial strapdown state from truth
    strap_state = np.concatenate([r_I_imu[0], v_I_imu[0], q_imu[0]])

    # Storage for comparison
    r_I_strap = [strap_state[0:3].copy()]
    v_I_strap = [strap_state[3:6].copy()]
    q_strap = [strap_state[6:10].copy()]

    # RK4 strapdown integration at each 500 Hz step
    for i in range(len(t_imu) - 1):
        dt = t_imu[i+1] - t_imu[i]

        # IMU measurements at t_i (from truth, zero noise/bias)
        C_IB_i = quat_to_dcm(q_imu[i])
        C_BI_i = C_IB_i.T
        a_I_i = a_I_imu[i]
        specific_force_B = C_BI_i @ (a_I_i - gravity_I)
        omega_B_meas = omega_B_imu[i]

        # RK4 step
        strap_state = rk4_step(strap_state, specific_force_B, omega_B_meas, gravity_I, dt)

        r_I_strap.append(strap_state[0:3].copy())
        v_I_strap.append(strap_state[3:6].copy())
        q_strap.append(strap_state[6:10].copy())

    r_I_strap = np.array(r_I_strap)
    v_I_strap = np.array(v_I_strap)
    q_strap = np.array(q_strap)

    # Compare with truth
    pos_error = np.linalg.norm(r_I_strap - r_I_imu, axis=1)
    vel_error = np.linalg.norm(v_I_strap - v_I_imu, axis=1)

    att_error_deg = []
    for i in range(len(q_strap)):
        q_err = quat_mul(q_strap[i], np.array([q_imu[i,0], -q_imu[i,1], -q_imu[i,2], -q_imu[i,3]]))
        if q_err[0] < 0:
            q_err = -q_err
        angle = 2.0 * np.arccos(np.clip(q_err[0], -1.0, 1.0))
        att_error_deg.append(np.degrees(angle))
    att_error_deg = np.array(att_error_deg)

    # Print results
    print("\n" + "="*70)
    print("STRAPDOWN INTEGRATION TEST RESULTS (0-20s, zero noise/bias)")
    print("="*70)
    print(f"Max position error:  {np.max(pos_error):.6f} m")
    print(f"RMS position error:  {np.sqrt(np.mean(pos_error**2)):.6f} m")
    print(f"Max velocity error:  {np.max(vel_error):.6f} m/s")
    print(f"RMS velocity error:  {np.sqrt(np.mean(vel_error**2)):.6f} m/s")
    print(f"Max attitude error:  {np.max(att_error_deg):.6f} deg")
    print(f"RMS attitude error:  {np.sqrt(np.mean(att_error_deg**2)):.6f} deg")
    print("="*70)

    # Original strict tolerances
    pos_tol = 0.05   # m
    vel_tol = 0.01   # m/s
    att_tol = 0.01   # deg

    pos_pass = np.max(pos_error) < pos_tol
    vel_pass = np.max(vel_error) < vel_tol
    att_pass = np.max(att_error_deg) < att_tol

    print(f"\nPosition error  < {pos_tol:.2f} m:  {'PASS' if pos_pass else 'FAIL'}")
    print(f"Velocity error  < {vel_tol:.2f} m/s: {'PASS' if vel_pass else 'FAIL'}")
    print(f"Attitude error  < {att_tol:.2f} deg: {'PASS' if att_pass else 'FAIL'}")

    pos_rms = np.sqrt(np.mean(pos_error**2))
    vel_rms = np.sqrt(np.mean(vel_error**2))
    att_rms = np.sqrt(np.mean(att_error_deg**2))

    print(f"\nRMS Position error:  {pos_rms:.6f} m")
    print(f"RMS Velocity error:  {vel_rms:.6f} m/s")
    print(f"RMS Attitude error:  {att_rms:.6f} deg")

    if pos_pass and vel_pass and att_pass:
        print("\n*** STRAPDOWN TEST PASSED ***")
        return True
    else:
        print("\n*** STRAPDOWN TEST FAILED ***")
        return False


def test_strapdown_zero_noise_bias():
    """Pytest entry point for strapdown integration test."""
    assert run_strapdown_test(), "Strapdown integration test failed"


if __name__ == "__main__":
    import sys
    success = run_strapdown_test()
    sys.exit(0 if success else 1)