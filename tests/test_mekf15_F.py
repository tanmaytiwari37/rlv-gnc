"""
F-matrix check for MEKF15.

Propagates truth and nominal with same IMU data for 0.1s;
actual error should ≈ Phi @ dx0 (second-order agreement).
"""

import numpy as np
from numpy.random import Generator, PCG64

from rlv_gnc.core.config import SensorConfig
from rlv_gnc.navigation.mekf15 import MEKF15, MEKFState, MEKFConfig, create_mekf15
from rlv_gnc.core.quaternion import quat_mul, quat_normalize, quat_to_dcm


def test_F_matrix_check():
    """Test that F matrix matches finite-difference error propagation."""

    # Create MEKF with zero noise for clean test
    # Use 500 Hz IMU rate to match strapdown test
    config = SensorConfig(
        imu_rate=500.0,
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

    mekf = create_mekf15(config)

    # Initial nominal state
    r0 = np.array([1000.0, 10.0, 5.0])
    v0 = np.array([-50.0, 2.0, -1.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])  # Level
    b_a0 = np.array([0.01, -0.02, 0.005])
    b_g0 = np.array([0.001, -0.0005, 0.0002])

    # Initial error state (small)
    dx0 = np.array([
        0.1, -0.05, 0.02,      # dr [m]
        0.01, -0.005, 0.003,   # dv [m/s]
        np.deg2rad(0.1), np.deg2rad(-0.05), np.deg2rad(0.02),  # dtheta [rad]
        0.001, -0.002, 0.0005, # db_a [m/s^2]
        0.0001, -0.00005, 0.00002  # db_g [rad/s]
    ])

    # True state = nominal + error (using multiplicative attitude error)
    # For small errors: q_true = q_nom ⊗ [1, 0.5*dtheta]
    dq = np.array([1.0, *(0.5 * dx0[6:9])])
    dq = quat_normalize(dq)
    q_true = quat_mul(q0, dq)
    r_true = r0 + dx0[0:3]
    v_true = v0 + dx0[3:6]
    b_a_true = b_a0 + dx0[9:12]
    b_g_true = b_g0 + dx0[12:15]

    # Initialize nominal state
    state = mekf.initialize(r0, v0, q0, b_a=b_a0, b_g=b_g0)

    # IMU measurements (constant for simplicity)
    # True specific force in body frame: a_true_B = C_true^T (vdot_true - g_I)
    # But we'll just use constant measurements that would produce known motion
    # For a stationary hover: a_meas = [0, 0, g] in body frame (level)
    a_meas = np.array([0.0, 0.0, 9.81])
    w_meas = np.array([0.0, 0.0, 0.0])

    dt = 0.002
    steps = 50  # 0.1s total at 500 Hz

    # Propagate TRUE state using same IMU data (simulating truth)
    # This is the "truth" propagation with the actual IMU measurements
    # that include the true biases
    # Use trapezoidal integration (2nd order) to match MEKF predict
    r_true_prop = r_true.copy()
    v_true_prop = v_true.copy()
    q_true_prop = q_true.copy()
    b_a_true_prop = b_a_true.copy()
    b_g_true_prop = b_g_true.copy()

    for i in range(steps):
        # True bias-corrected measurements at start of step
        a_hat_true_start = a_meas - b_a_true_prop
        w_hat_true_start = w_meas - b_g_true_prop

        C_true_start = quat_to_dcm(q_true_prop)

        # Acceleration at start
        a_start = C_true_start @ a_hat_true_start + np.array([-9.81, 0.0, 0.0])

        # Quaternion propagation (exact exponential map for constant angular velocity)
        rot_vec = 0.5 * w_hat_true_start * dt
        theta = np.linalg.norm(rot_vec)
        if theta < 1e-12:
            dq = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            half_theta = 0.5 * theta
            dq = np.array([np.cos(half_theta), *(np.sin(half_theta) / theta * rot_vec)])
        q_new = quat_normalize(quat_mul(q_true_prop, dq))
        C_new = quat_to_dcm(q_new)

        # Acceleration at end (biases constant over dt for RW)
        a_hat_true_end = a_meas - b_a_true_prop
        a_end = C_new @ a_hat_true_end + np.array([-9.81, 0.0, 0.0])

        # Trapezoidal rule for velocity
        v_new = v_true_prop + 0.5 * dt * (a_start + a_end)

        # Trapezoidal rule for position
        r_new = r_true_prop + 0.5 * dt * (v_true_prop + v_new)

        # Update true state
        r_true_prop = r_new
        v_true_prop = v_new
        q_true_prop = q_new

    # Propagate NOMINAL state using MEKF predict
    for i in range(steps):
        state = mekf.predict(state, a_meas, w_meas, dt)

    # Compute actual error at final time
    dr_actual = r_true_prop - state.r_I
    dv_actual = v_true_prop - state.v_I

    # Attitude error: dtheta = 2 * vec(q_nom^-1 ⊗ q_true)
    q_nom_inv = np.array([state.q_IB[0], -state.q_IB[1], -state.q_IB[2], -state.q_IB[3]])
    q_err = quat_mul(q_nom_inv, q_true_prop)
    if q_err[0] < 0:
        q_err = -q_err
    dtheta_actual = 2.0 * q_err[1:]

    db_a_actual = b_a_true_prop - state.b_a
    db_g_actual = b_g_true_prop - state.b_g

    dx_actual = np.concatenate([dr_actual, dv_actual, dtheta_actual, db_a_actual, db_g_actual])

    # Now compute predicted error using Phi matrix
    # Compute Phi at each step and multiply (since F is evaluated at nominal state)
    # Re-run the nominal propagation to collect Phi matrices
    state_for_phi = mekf.initialize(r0, v0, q0, b_a=b_a0, b_g=b_g0)
    Phi_total = np.eye(15)

    for i in range(steps):
        C_hat = quat_to_dcm(state_for_phi.q_IB)
        a_hat = a_meas - state_for_phi.b_a
        w_hat = w_meas - state_for_phi.b_g

        F = mekf._build_F(C_hat, a_hat, w_hat)
        G = mekf._build_G(C_hat)

        Fdt = F * dt
        Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
        Phi_total = Phi_step @ Phi_total

        # Also propagate nominal state (same as before)
        state_for_phi = mekf.predict(state_for_phi, a_meas, w_meas, dt)

    dx_predicted = Phi_total @ dx0

    # Compare
    print("="*70)
    print("F-MATRIX CHECK (0.1s propagation, zero noise)")
    print("="*70)
    print(f"{'State':<12} {'Actual':>12} {'Predicted':>12} {'Diff':>12} {'Rel Err':>10}")
    print("-"*70)

    labels = ['dr_x', 'dr_y', 'dr_z', 'dv_x', 'dv_y', 'dv_z',
              'dtheta_x', 'dtheta_y', 'dtheta_z',
              'db_a_x', 'db_a_y', 'db_a_z',
              'db_g_x', 'db_g_y', 'db_g_z']

    max_rel_err = 0.0
    for i, label in enumerate(labels):
        actual = dx_actual[i]
        pred = dx_predicted[i]
        diff = abs(actual - pred)
        rel_err = diff / (abs(pred) + 1e-12)
        max_rel_err = max(max_rel_err, rel_err)
        print(f"{label:<12} {actual:>12.6e} {pred:>12.6e} {diff:>12.6e} {rel_err:>10.3f}")

    print("-"*70)
    print(f"Max relative error: {max_rel_err:.6f}")
    print(f"Threshold: 1e-2 (second-order agreement expected for dx~0.1 rad)")
    print("="*70)

    # Check that max relative error < 1e-2
    # Second-order agreement: error ~ O(dx^2) ~ 1% for dx ~ 0.1 rad
    assert max_rel_err < 1e-2, f"F mismatch {max_rel_err:.4f}"

if __name__ == "__main__":
    test_F_matrix_check()
    print("Test passed")