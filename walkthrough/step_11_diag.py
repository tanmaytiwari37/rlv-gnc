#!/usr/bin/env python3
"""
Step 11 Diagnostics: A (biases), B (NEES convention), C (Jacobian check), D (ablation)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import MEKF15, MEKFConfig, create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_error, quat_mul, quat_conj, quat_normalize


def compute_attitude_split(q_true: np.ndarray, q_est: np.ndarray) -> tuple:
    """Decompose attitude error into TILT and ROLL."""
    C_true = quat_to_dcm(q_true)
    C_est = quat_to_dcm(q_est)
    x_true = C_true[:, 0]
    x_est = C_est[:, 0]

    cos_tilt = np.clip(np.dot(x_true, x_est), -1.0, 1.0)
    tilt = np.degrees(np.arccos(cos_tilt))

    y_true = C_true[:, 1]
    z_true = C_true[:, 2]
    y_est = C_est[:, 1]
    z_est = C_est[:, 2]

    roll = np.degrees(np.arctan2(np.dot(y_est, z_true), np.dot(y_est, y_true)))
    return tilt, roll


def check_A_biases(imu_meas, gnss_meas, radar_meas, sensor_config, truth_log):
    """A. Bias = 0 mystery: print TRUE biases and filter's estimated biases at t=0,10,20,40s."""
    print("\n" + "=" * 70)
    print("CHECK A: TRUE BIASES vs FILTER ESTIMATES")
    print("=" * 70)

    # Re-run sensor suite to track true biases at IMU steps
    suite = SensorSuite(sensor_config, seed=0)

    t_truth = truth_log['t']
    r_I_truth = truth_log['r_I']
    v_I_truth = truth_log['v_I']
    q_truth = truth_log['q']
    omega_B_truth = truth_log['omega_B']
    a_I_truth = truth_log['a_I']

    true_biases_history = []
    for i in range(len(t_truth)):
        t = t_truth[i]
        r_I = r_I_truth[i]
        v_I = v_I_truth[i]
        q = q_truth[i]
        omega_B = omega_B_truth[i]
        a_I = a_I_truth[i]

        C_IB = quat_to_dcm(q)
        C_BI = C_IB.T
        true_accel_B = C_BI @ a_I
        gravity_I = np.array([-9.81, 0.0, 0.0])

        suite.step_imu(t, true_accel_B, omega_B, gravity_I, C_IB)
        suite.step_gnss(t, r_I, v_I)
        suite.step_radar(t, r_I, C_IB)

        if abs(t - 0.0) < 0.01 or abs(t - 10.0) < 0.01 or abs(t - 20.0) < 0.01 or abs(t - 40.0) < 0.01:
            ba, bg = suite.get_biases()
            true_biases_history.append((t, ba.copy(), bg.copy()))

    # Run MEKF and track estimated biases
    mekf = create_mekf15(sensor_config)
    r0 = np.array([1000.0, 0.0, 300.0])
    v0 = np.array([-50.0, 0.0, -10.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    state = mekf.initialize(r0, v0, q0)

    gnss_dict = {m.t: m for m in gnss_meas}
    radar_dict = {m.t: m for m in radar_meas}

    est_biases_history = []
    for imu in imu_meas:
        t = imu.t
        state = mekf.predict(state, imu.accel, imu.gyro, 1.0 / sensor_config.imu_rate)

        gnss = gnss_dict.get(t)
        radar = radar_dict.get(t)

        if gnss:
            state = mekf.update_gnss_pos(state, gnss.pos)
            state = mekf.update_gnss_vel(state, gnss.vel)
        if radar:
            state = mekf.update_radar(state, radar.altitude)

        if abs(t - 0.0) < 0.01 or abs(t - 10.0) < 0.01 or abs(t - 20.0) < 0.01 or abs(t - 40.0) < 0.01:
            est_biases_history.append((t, state.b_a.copy(), state.b_g.copy()))

    print(f"{'Time':>6}  {'True ba':>30}  {'Est ba':>30}  {'True bg':>30}  {'Est bg':>30}")
    print(f"{'[s]':>6}  {'[m/s^2]':>30}  {'[m/s^2]':>30}  {'[rad/s]':>30}  {'[rad/s]':>30}")
    print("-" * 140)

    for (t_t, ba_t, bg_t), (t_e, ba_e, bg_e) in zip(true_biases_history, est_biases_history):
        print(f"{t_t:6.1f}  {str(ba_t):>30}  {str(ba_e):>30}  {str(bg_t):>30}  {str(bg_e):>30}")

    return true_biases_history, est_biases_history


def check_B_nees_convention(imu_meas, gnss_meas, radar_meas, sensor_config, truth_log):
    """B. Check NEES convention: q_true = q_hat ⊗ dq(dtheta), so dtheta = 2*vec(q_hat^-1 ⊗ q_true).
    e = x_true - x_hat for all other blocks. Check sum of block NEES equals full NEES."""
    print("\n" + "=" * 70)
    print("CHECK B: NEES CONVENTION")
    print("=" * 70)

    mekf = create_mekf15(sensor_config)
    r0 = np.array([1000.0, 0.0, 300.0])
    v0 = np.array([-50.0, 0.0, -10.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    state = mekf.initialize(r0, v0, q0)

    gnss_dict = {m.t: m for m in gnss_meas}
    radar_dict = {m.t: m for m in radar_meas}

    t_truth = truth_log['t']
    r_truth = truth_log['r_I']
    v_truth = truth_log['v_I']
    q_truth = truth_log['q']

    nees_full_list = []
    nees_block_sum_list = []

    for imu in imu_meas:
        t = imu.t
        state = mekf.predict(state, imu.accel, imu.gyro, 1.0 / sensor_config.imu_rate)

        gnss = gnss_dict.get(t)
        radar = radar_dict.get(t)

        if gnss:
            state = mekf.update_gnss_pos(state, gnss.pos)
            state = mekf.update_gnss_vel(state, gnss.vel)
        if radar:
            state = mekf.update_radar(state, radar.altitude)

        if t < 5.0:
            continue

        idx = np.argmin(np.abs(t_truth - t))

        # Convention: q_true = q_hat ⊗ dq(dtheta)
        # q_err = q_hat^-1 ⊗ q_true
        q_hat = state.q_IB
        q_t = q_truth[idx]
        q_hat_inv = quat_conj(q_hat)
        q_err = quat_mul(q_hat_inv, q_t)

        if q_err[0] < 0:
            q_err = -q_err
        dtheta = 2.0 * q_err[1:]

        dr = r_truth[idx] - state.r_I  # e = x_true - x_hat
        dv = v_truth[idx] - state.v_I

        dx = np.zeros(15)
        dx[0:3] = dr
        dx[3:6] = dv
        dx[6:9] = dtheta
        dx[9:12] = 0.0  # bias errors unknown, assume zero
        dx[12:15] = 0.0

        P = state.P

        # Full NEES
        try:
            nees_full = dx @ np.linalg.inv(P) @ dx
        except np.linalg.LinAlgError:
            continue

        # Block NEES
        nees_pos = dr @ np.linalg.inv(P[0:3, 0:3]) @ dr
        nees_vel = dv @ np.linalg.inv(P[3:6, 3:6]) @ dv
        nees_att = dtheta @ np.linalg.inv(P[6:9, 6:9]) @ dtheta
        nees_ba = 0.0  # zero bias error
        nees_bg = 0.0

        nees_block_sum = nees_pos + nees_vel + nees_att + nees_ba + nees_bg

        nees_full_list.append(nees_full)
        nees_block_sum_list.append(nees_block_sum)

    nees_full_arr = np.array(nees_full_list)
    nees_block_sum_arr = np.array(nees_block_sum_list)

    diff = np.abs(nees_full_arr - nees_block_sum_arr)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    print(f"Full NEES mean: {np.mean(nees_full_arr):.3f}")
    print(f"Sum of block NEES mean: {np.mean(nees_block_sum_arr):.3f}")
    print(f"Max |full - block_sum|: {max_diff:.6f}")
    print(f"Mean |full - block_sum|: {mean_diff:.6f}")

    if max_diff > 1e-10:
        print("WARNING: Full NEES != sum of block NEES! Convention mismatch.")
    else:
        print("OK: Full NEES == sum of block NEES")

    return nees_full_arr, nees_block_sum_arr


def check_C_radar_jacobian(sensor_config, mekf_config):
    """C. Radar Jacobian vs finite differences at ~5 deg tilt, h=500m."""
    print("\n" + "=" * 70)
    print("CHECK C: RADAR JACOBIAN FINITE-DIFFERENCE CHECK")
    print("=" * 70)

    mekf = create_mekf15(sensor_config)

    # Create state with ~5 deg tilt and h=500m
    # 5 deg tilt about y-axis (pitch)
    tilt_rad = np.deg2rad(5.0)
    q_IB = np.array([np.cos(tilt_rad/2), 0.0, np.sin(tilt_rad/2), 0.0])  # pitch
    r_I = np.array([500.0, 0.0, 0.0])  # h=500m
    v_I = np.array([-50.0, 0.0, -10.0])
    b_a = np.zeros(3)
    b_g = np.zeros(3)

    state = mekf.initialize(r_I, v_I, q_IB, b_a=b_a, b_g=b_g)

    C_hat = quat_to_dcm(state.q_IB)
    h_hat = state.r_I[0]
    c_hat = C_hat[0, 0]

    print(f"Test state: h_hat={h_hat:.1f}m, c_hat={c_hat:.6f}, tilt={np.degrees(np.arccos(c_hat)):.2f}deg")

    # Analytic H from formulas_s11.md
    e1 = np.array([1.0, 0.0, 0.0])
    H_analytic = np.zeros((1, 15))
    H_analytic[0, 0:3] = (1.0 / c_hat) * e1
    e1_cross = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]])  # skew(e1)
    H_analytic[0, 6:9] = (h_hat / (c_hat * c_hat)) * (e1 @ C_hat @ e1_cross)

    # Finite difference H
    eps = 1e-6
    H_fd = np.zeros((1, 15))

    def radar_measurement(state_test):
        C = quat_to_dcm(state_test.q_IB)
        h = state_test.r_I[0]
        c = C[0, 0]
        return h / c if abs(c) > 1e-6 else 0.0

    rho0 = radar_measurement(state)

    for i in range(15):
        dx = np.zeros(15)
        dx[i] = eps

        # Inject error
        state_pert = state.copy()
        state_pert.r_I += dx[0:3]
        state_pert.v_I += dx[3:6]
        # Attitude perturbation
        dtheta = dx[6:9]
        if np.linalg.norm(dtheta) > 1e-12:
            dq = np.array([1.0, *(0.5 * dtheta)])
            dq = dq / np.linalg.norm(dq)
            state_pert.q_IB = quat_normalize(quat_mul(state_pert.q_IB, dq))
        state_pert.b_a += dx[9:12]
        state_pert.b_g += dx[12:15]

        rho_pert = radar_measurement(state_pert)
        H_fd[0, i] = (rho_pert - rho0) / eps

    # Compare - use absolute error for components where analytic is near zero
    abs_err = np.abs(H_analytic - H_fd)
    max_abs_err = np.max(abs_err)
    # Relative error only where analytic is not tiny
    mask = np.abs(H_analytic) > 1e-6
    if np.any(mask):
        max_rel_err = np.max(np.abs(H_analytic[mask] - H_fd[mask]) / np.abs(H_analytic[mask]))
    else:
        max_rel_err = 0.0

    print(f"Analytic H: {H_analytic}")
    print(f"FD H:       {H_fd}")
    print(f"Max absolute error: {max_abs_err:.6e}")
    print(f"Max relative error (where analytic > 1e-6): {max_rel_err:.6e}")

    if max_abs_err < 1e-4:
        print("OK: Radar H matches FD (abs error < 1e-4)")
    else:
        print("FAIL: Radar H mismatch > 1e-4")

    # Also check GNSS H (trivial, but verify)
    print("\nGNSS H check (should be identity):")
    H_gnss_pos = np.zeros((3, 15))
    H_gnss_pos[:, 0:3] = np.eye(3)
    H_gnss_vel = np.zeros((3, 15))
    H_gnss_vel[:, 3:6] = np.eye(3)

    # FD check for GNSS
    H_gnss_pos_fd = np.zeros((3, 15))
    H_gnss_vel_fd = np.zeros((3, 15))
    for i in range(15):
        dx = np.zeros(15)
        dx[i] = eps
        state_pert = state.copy()
        state_pert.r_I += dx[0:3]
        state_pert.v_I += dx[3:6]
        dtheta = dx[6:9]
        if np.linalg.norm(dtheta) > 1e-12:
            dq = np.array([1.0, *(0.5 * dtheta)])
            dq = dq / np.linalg.norm(dq)
            state_pert.q_IB = quat_normalize(quat_mul(state_pert.q_IB, dq))
        state_pert.b_a += dx[9:12]
        state_pert.b_g += dx[12:15]
        H_gnss_pos_fd[:, i] = state_pert.r_I - state.r_I
        H_gnss_vel_fd[:, i] = state_pert.v_I - state.v_I
    H_gnss_pos_fd /= eps
    H_gnss_vel_fd /= eps

    err_pos = np.max(np.abs(H_gnss_pos - H_gnss_pos_fd))
    err_vel = np.max(np.abs(H_gnss_vel - H_gnss_vel_fd))
    print(f"  GNSS pos H max abs error: {err_pos:.2e}")
    print(f"  GNSS vel H max abs error: {err_vel:.2e}")

    return max_rel_err


def check_D_ablation(imu_meas, gnss_meas, radar_meas, sensor_config, truth_log):
    """D. Ablation: rerun with radar updates OFF (GNSS only)."""
    print("\n" + "=" * 70)
    print("CHECK D: ABLATION - GNSS ONLY (no radar)")
    print("=" * 70)

    mekf = create_mekf15(sensor_config)
    r0 = np.array([1000.0, 0.0, 300.0])
    v0 = np.array([-50.0, 0.0, -10.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    state = mekf.initialize(r0, v0, q0)

    gnss_dict = {m.t: m for m in gnss_meas}
    # radar_dict = {m.t: m for m in radar_meas}  # DISABLED

    t_hist = []
    r_est = []
    v_est = []
    q_est = []
    P_hist = []

    t_truth = truth_log['t']
    r_truth = truth_log['r_I']
    v_truth = truth_log['v_I']
    q_truth = truth_log['q']

    pos_err = []
    vel_err = []
    att_err = []
    tilt_err = []
    roll_err = []
    nees_vals = []
    nees_pos = []
    nees_vel = []
    nees_att = []
    nees_ba = []
    nees_bg = []

    for imu in imu_meas:
        t = imu.t
        state = mekf.predict(state, imu.accel, imu.gyro, 1.0 / sensor_config.imu_rate)

        gnss = gnss_dict.get(t)
        # radar = radar_dict.get(t)  # DISABLED

        if gnss:
            state = mekf.update_gnss_pos(state, gnss.pos)
            state = mekf.update_gnss_vel(state, gnss.vel)
        # if radar: state = mekf.update_radar(state, radar.altitude)  # DISABLED

        t_hist.append(t)
        r_est.append(state.r_I.copy())
        v_est.append(state.v_I.copy())
        q_est.append(state.q_IB.copy())
        P_hist.append(state.P.copy())

        if t < 5.0:
            continue

        idx = np.argmin(np.abs(t_truth - t))
        dr = r_est[-1] - r_truth[idx]
        dv = v_est[-1] - v_truth[idx]
        q_err = quat_error(q_truth[idx], q_est[-1])
        if q_err[0] < 0:
            q_err = -q_err
        dtheta = 2.0 * q_err[1:]
        tilt, roll = compute_attitude_split(q_truth[idx], q_est[-1])

        pos_err.append(np.linalg.norm(dr))
        vel_err.append(np.linalg.norm(dv))
        att_err.append(np.degrees(np.linalg.norm(dtheta)))
        tilt_err.append(tilt)
        roll_err.append(abs(roll))

        P = P_hist[-1]
        try:
            nees_p = dr @ np.linalg.inv(P[0:3, 0:3]) @ dr
            nees_v = dv @ np.linalg.inv(P[3:6, 3:6]) @ dv
            nees_a = dtheta @ np.linalg.inv(P[6:9, 6:9]) @ dtheta
            nees_pos.append(nees_p)
            nees_vel.append(nees_v)
            nees_att.append(nees_a)
            nees_ba.append(0.0)
            nees_bg.append(0.0)
            dx = np.zeros(15)
            dx[0:3] = dr
            dx[3:6] = dv
            dx[6:9] = dtheta
            nees = dx @ np.linalg.inv(P) @ dx
            nees_vals.append(nees)
        except np.linalg.LinAlgError:
            pass

    pos_rms = np.sqrt(np.mean(np.array(pos_err)**2)) if pos_err else 0.0
    vel_rms = np.sqrt(np.mean(np.array(vel_err)**2)) if vel_err else 0.0
    att_rms = np.sqrt(np.mean(np.array(att_err)**2)) if att_err else 0.0
    tilt_rms = np.sqrt(np.mean(np.array(tilt_err)**2)) if tilt_err else 0.0
    roll_rms = np.sqrt(np.mean(np.array(roll_err)**2)) if roll_err else 0.0

    nees_vals = np.array(nees_vals)
    nees_mean = np.mean(nees_vals) if len(nees_vals) > 0 else 0.0
    chi2_low = chi2.ppf(0.025, 15)
    chi2_high = chi2.ppf(0.975, 15)
    nees_inside = 100.0 * np.sum((nees_vals >= chi2_low) & (nees_vals <= chi2_high)) / len(nees_vals) if len(nees_vals) > 0 else 0.0

    print(f"Position RMS: {pos_rms:.3f} m")
    print(f"Velocity RMS: {vel_rms:.3f} m/s")
    print(f"Attitude RMS: {att_rms:.3f} deg")
    print(f"Tilt RMS: {tilt_rms:.3f} deg")
    print(f"Roll RMS: {roll_rms:.3f} deg")
    print(f"NEES mean: {nees_mean:.3f} (expected 15)")
    print(f"NEES in band: {nees_inside:.1f}%")
    print(f"Per-block NEES: pos={np.mean(nees_pos):.3f}, vel={np.mean(nees_vel):.3f}, att={np.mean(nees_att):.3f}, ba={np.mean(nees_ba):.3f}, bg={np.mean(nees_bg):.3f}")

    # Filter 1-sigma for tilt/roll
    tilt_sigma = []
    roll_sigma = []
    for P in P_hist[len(P_hist)//2:]:  # second half
        P_att = P[6:9, 6:9]
        tilt_var = P_att[1, 1] + P_att[2, 2]
        roll_var = P_att[0, 0]
        tilt_sigma.append(np.degrees(np.sqrt(tilt_var)))
        roll_sigma.append(np.degrees(np.sqrt(roll_var)))
    print(f"Filter 1-sigma tilt: {np.mean(tilt_sigma):.3f} deg")
    print(f"Filter 1-sigma roll: {np.mean(roll_sigma):.3f} deg")

    return {
        'pos_rms': pos_rms, 'vel_rms': vel_rms, 'att_rms': att_rms,
        'tilt_rms': tilt_rms, 'roll_rms': roll_rms,
        'nees_mean': nees_mean, 'nees_inside': nees_inside,
        'nees_pos': np.mean(nees_pos), 'nees_vel': np.mean(nees_vel), 'nees_att': np.mean(nees_att)
    }


def main():
    cfg = load_config()
    sensor_config = cfg.sensors
    mekf_config = MEKFConfig.from_sensor_config(sensor_config)

    print("=" * 70)
    print("Step 11 Diagnostics (seed=0, 500 Hz truth)")
    print("=" * 70)

    # 1. Run simulation with truth logging at 500 Hz
    print("\n[1/5] Running simulate_landing(truth_log=True, truth_log_hz=500, seed=0)...")
    result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
    truth_log = result.truth_log
    print(f"    Truth log: {len(truth_log['t'])} samples")

    # 2. Generate sensor data
    print("\n[2/5] Generating sensor measurements...")
    suite = SensorSuite(sensor_config, seed=0)
    t_truth = truth_log['t']
    r_I_truth = truth_log['r_I']
    v_I_truth = truth_log['v_I']
    q_truth = truth_log['q']
    omega_B_truth = truth_log['omega_B']
    a_I_truth = truth_log['a_I']

    imu_meas = []
    gnss_meas = []
    radar_meas = []

    for i in range(len(t_truth)):
        t = t_truth[i]
        r_I = r_I_truth[i]
        v_I = v_I_truth[i]
        q = q_truth[i]
        omega_B = omega_B_truth[i]
        a_I = a_I_truth[i]

        C_IB = quat_to_dcm(q)
        C_BI = C_IB.T
        true_accel_B = C_BI @ a_I
        gravity_I = np.array([-9.81, 0.0, 0.0])

        imu = suite.step_imu(t, true_accel_B, omega_B, gravity_I, C_IB)
        if imu:
            imu_meas.append(imu)

        gnss = suite.step_gnss(t, r_I, v_I)
        if gnss:
            gnss_meas.append(gnss)

        radar = suite.step_radar(t, r_I, C_IB)
        if radar:
            radar_meas.append(radar)

    print(f"    IMU: {len(imu_meas)}, GNSS: {len(gnss_meas)}, Radar: {len(radar_meas)}")

    # Run checks
    check_A_biases(imu_meas, gnss_meas, radar_meas, sensor_config, truth_log)
    check_B_nees_convention(imu_meas, gnss_meas, radar_meas, sensor_config, truth_log)
    check_C_radar_jacobian(sensor_config, mekf_config)
    check_D_ablation(imu_meas, gnss_meas, radar_meas, sensor_config, truth_log)

    return 0


if __name__ == "__main__":
    exit(main())