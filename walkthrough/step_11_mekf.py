#!/usr/bin/env python3
"""
Step 11: MEKF15 Offline Validation

Run simulate_landing(truth_log=True, truth_log_hz=500) for seed=0,
generate sensor data, run MEKF15 offline, and print detailed diagnostics.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite, IMUMeasurement, GNSSMeasurement, RadarMeasurement
from rlv_gnc.navigation.mekf15 import MEKF15, MEKFConfig, MEKFState, create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_error, quat_mul, quat_normalize


def generate_sensor_data(truth_log: dict, sensor_config: SensorConfig, seed: int = 0) -> tuple:
    """Generate IMU, GNSS, and radar measurements from truth trajectory.
    Also returns true bias history at each IMU step."""
    suite = SensorSuite(sensor_config, seed=seed)

    t_truth = truth_log['t']
    r_I_truth = truth_log['r_I']
    v_I_truth = truth_log['v_I']
    q_truth = truth_log['q']
    omega_B_truth = truth_log['omega_B']
    a_I_truth = truth_log['a_I']
    mass_truth = truth_log['mass']

    imu_meas = []
    gnss_meas = []
    radar_meas = []
    true_bias_history = []  # (t, b_a, b_g) at each IMU step

    for i in range(len(t_truth)):
        t = t_truth[i]
        r_I = r_I_truth[i]
        v_I = v_I_truth[i]
        q = q_truth[i]
        omega_B = omega_B_truth[i]
        a_I = a_I_truth[i]

        # Need true accel in body frame for IMU
        C_IB = quat_to_dcm(q)  # Body -> Inertial
        C_BI = C_IB.T  # Inertial -> Body
        true_accel_B = C_BI @ a_I

        # Gravity in inertial frame (UEN: x=up)
        gravity_I = np.array([-9.81, 0.0, 0.0])

        # Generate measurements
        imu = suite.step_imu(t, true_accel_B, omega_B, gravity_I, C_IB)
        if imu:
            imu_meas.append(imu)
            # Record true biases after IMU step (biases propagated inside step_imu)
            ba, bg = suite.get_biases()
            true_bias_history.append((t, ba.copy(), bg.copy()))

        gnss = suite.step_gnss(t, r_I, v_I)
        if gnss:
            gnss_meas.append(gnss)

        radar = suite.step_radar(t, r_I, C_IB)
        if radar:
            radar_meas.append(radar)

    return imu_meas, gnss_meas, radar_meas, true_bias_history


def run_mekf_offline(imu_meas, gnss_meas, radar_meas, sensor_config: SensorConfig,
                     truth_log, true_bias_history, seed=0, init_scale=1.0) -> tuple:
    """Run MEKF15 offline over sensor data.

    Initializes from TRUTH + error drawn from P0 (standard NEES setup).
    Uses the corrected timing: for k=1..N-1, predict from t_{k-1} to t_k using
    IMU sample from START of interval (imu_meas[k-1]), then apply measurements at t_k.
    """
    from rlv_gnc.core.quaternion import quat_mul, quat_normalize

    mekf = create_mekf15(sensor_config)
    rng = np.random.default_rng(seed + 1000)
    P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
    dx0 = init_scale * rng.multivariate_normal(np.zeros(15), P0)  # dx0 = x_true - x_est
    r_t, v_t, q_t = truth_log['r_I'][0], truth_log['v_I'][0], truth_log['q'][0]
    _, ba_t, bg_t = true_bias_history[0]
    dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
    dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
    q0 = quat_normalize(quat_mul(q_t, dq_conj))  # so that q_true = q_est ⊗ dq
    state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0.copy(),
                            b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])

    # Organize measurements by time
    gnss_dict = {m.t: m for m in gnss_meas}
    radar_dict = {m.t: m for m in radar_meas}

    # Results storage
    t_hist = []
    r_est = []
    v_est = []
    q_est = []
    b_a_est = []
    b_g_est = []
    P_hist = []

    # Loop from k=1 to N-1 (matching check_filter_model.py run_filter)
    for k in range(1, len(imu_meas)):
        dt = imu_meas[k].t - imu_meas[k-1].t
        # Predict using IMU sample from START of interval
        state = mekf.predict(state, imu_meas[k-1].accel, imu_meas[k-1].gyro, dt)
        t = imu_meas[k].t

        # Update if measurements available at t_k
        gnss = gnss_dict.get(t)
        radar = radar_dict.get(t)

        if gnss:
            state = mekf.update_gnss_pos(state, gnss.pos)
            state = mekf.update_gnss_vel(state, gnss.vel)

        if radar:
            state = mekf.update_radar(state, radar.altitude)

        # Log at t_k
        t_hist.append(t)
        r_est.append(state.r_I.copy())
        v_est.append(state.v_I.copy())
        q_est.append(state.q_IB.copy())
        b_a_est.append(state.b_a.copy())
        b_g_est.append(state.b_g.copy())
        P_hist.append(state.P.copy())

    return (np.array(t_hist), np.array(r_est), np.array(v_est),
            np.array(q_est), np.array(b_a_est), np.array(b_g_est),
            np.array(P_hist))


def compute_attitude_split(q_true: np.ndarray, q_est: np.ndarray) -> tuple:
    """
    Decompose attitude error into TILT (angle between body x-axes) and ROLL (rotation about body x).
    Returns (tilt_deg, roll_deg).
    """
    # True and estimated body x-axis in inertial frame
    C_true = quat_to_dcm(q_true)
    C_est = quat_to_dcm(q_est)
    x_true = C_true[:, 0]  # True body x-axis (thrust direction) in inertial
    x_est = C_est[:, 0]    # Estimated body x-axis in inertial

    # TILT = angle between true and estimated body x-axis
    cos_tilt = np.clip(np.dot(x_true, x_est), -1.0, 1.0)
    tilt = np.degrees(np.arccos(cos_tilt))

    # ROLL = rotation about body x-axis
    # Project estimated y,z axes onto plane perpendicular to true x-axis
    # Find rotation in that plane
    y_true = C_true[:, 1]
    z_true = C_true[:, 2]
    y_est = C_est[:, 1]
    z_est = C_est[:, 2]

    # Component of est y along true y (in plane perp to x)
    # Use cross product to get roll angle
    roll = np.degrees(np.arctan2(
        np.dot(y_est, z_true),  # sin component
        np.dot(y_est, y_true)   # cos component
    ))

    return tilt, roll


def compute_metrics(t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist,
                    truth_log, sensor_config, true_bias_history=None):
    """Compute RMS errors and NEES statistics after t=5s."""
    # Interpolate truth at MEKF times
    t_truth = truth_log['t']
    r_truth = truth_log['r_I']
    v_truth = truth_log['v_I']
    q_truth = truth_log['q']

    # Build true bias lookup
    true_ba_dict = {}
    true_bg_dict = {}
    if true_bias_history:
        for t, ba, bg in true_bias_history:
            true_ba_dict[round(t, 6)] = ba
            true_bg_dict[round(t, 6)] = bg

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

    for i, t in enumerate(t_hist):
        if t < 5.0:
            continue

        # Find closest truth index
        idx = np.argmin(np.abs(t_truth - t))

        # Position error: e = x_true - x_est (per formulas_s11.md)
        dr = r_truth[idx] - r_est[i]
        pos_err.append(np.linalg.norm(dr))

        # Velocity error: e = x_true - x_est
        dv = v_truth[idx] - v_est[i]
        vel_err.append(np.linalg.norm(dv))

        # Attitude error (total) - explicit convention: dq = q_est^-1 ⊗ q_true
        qe = q_est[i]
        qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
        dqe = quat_mul(qe_conj, q_truth[idx])
        if dqe[0] < 0:
            dqe = -dqe
        dtheta = 2.0 * dqe[1:]
        att_err.append(np.degrees(np.linalg.norm(dtheta)))

        # Attitude split
        tilt, roll = compute_attitude_split(q_truth[idx], q_est[i])
        tilt_err.append(tilt)
        roll_err.append(abs(roll))

        # True bias errors
        t_key = round(t, 6)
        true_ba = true_ba_dict.get(t_key, np.zeros(3))
        true_bg = true_bg_dict.get(t_key, np.zeros(3))
        db_a = true_ba - b_a_est[i]
        db_g = true_bg - b_g_est[i]

        # NEES blocks
        P = P_hist[i]
        try:
            # Position block (3)
            nees_p = dr @ np.linalg.inv(P[0:3, 0:3]) @ dr
            nees_pos.append(nees_p)

            # Velocity block (3)
            nees_v = dv @ np.linalg.inv(P[3:6, 3:6]) @ dv
            nees_vel.append(nees_v)

            # Attitude block (3)
            nees_a = dtheta @ np.linalg.inv(P[6:9, 6:9]) @ dtheta
            nees_att.append(nees_a)

            # Accel bias block (3)
            nees_ba.append(db_a @ np.linalg.inv(P[9:12, 9:12]) @ db_a)

            # Gyro bias block (3)
            nees_bg.append(db_g @ np.linalg.inv(P[12:15, 12:15]) @ db_g)

            # Full NEES (15)
            dx = np.zeros(15)
            dx[0:3] = dr
            dx[3:6] = dv
            dx[6:9] = dtheta
            dx[9:12] = db_a
            dx[12:15] = db_g
            nees = dx @ np.linalg.inv(P) @ dx
            nees_vals.append(nees)
        except np.linalg.LinAlgError:
            pass

    pos_rms = np.sqrt(np.mean(np.array(pos_err)**2)) if pos_err else 0.0
    vel_rms = np.sqrt(np.mean(np.array(vel_err)**2)) if vel_err else 0.0
    att_rms = np.sqrt(np.mean(np.array(att_err)**2)) if att_err else 0.0
    tilt_rms = np.sqrt(np.mean(np.array(tilt_err)**2)) if tilt_err else 0.0
    roll_rms = np.sqrt(np.mean(np.array(roll_err)**2)) if roll_err else 0.0

    # NEES stats
    chi2_low = chi2.ppf(0.025, 15)
    chi2_high = chi2.ppf(0.975, 15)
    nees_vals = np.array(nees_vals)
    nees_mean = np.mean(nees_vals) if len(nees_vals) > 0 else 0.0
    nees_below = 100.0 * np.sum(nees_vals < chi2_low) / len(nees_vals) if len(nees_vals) > 0 else 0.0
    nees_inside = 100.0 * np.sum((nees_vals >= chi2_low) & (nees_vals <= chi2_high)) / len(nees_vals) if len(nees_vals) > 0 else 0.0
    nees_above = 100.0 * np.sum(nees_vals > chi2_high) / len(nees_vals) if len(nees_vals) > 0 else 0.0

    # Per-block mean NEES
    nees_pos_mean = np.mean(nees_pos) if nees_pos else 0.0
    nees_vel_mean = np.mean(nees_vel) if nees_vel else 0.0
    nees_att_mean = np.mean(nees_att) if nees_att else 0.0
    nees_ba_mean = np.mean(nees_ba) if nees_ba else 0.0
    nees_bg_mean = np.mean(nees_bg) if nees_bg else 0.0

    # Filter's mean 1-sigma for tilt/roll (from covariance)
    tilt_sigma = []
    roll_sigma = []
    for i, t in enumerate(t_hist):
        if t < 5.0:
            continue
        P = P_hist[i]
        # Attitude covariance in body frame
        P_att = P[6:9, 6:9]
        # Tilt variance = variance of rotation about y and z axes
        tilt_var = P_att[1, 1] + P_att[2, 2]
        # Roll variance = variance of rotation about x axis
        roll_var = P_att[0, 0]
        tilt_sigma.append(np.degrees(np.sqrt(tilt_var)))
        roll_sigma.append(np.degrees(np.sqrt(roll_var)))

    mean_tilt_sigma = np.mean(tilt_sigma) if tilt_sigma else 0.0
    mean_roll_sigma = np.mean(roll_sigma) if roll_sigma else 0.0

    return {
        'pos_rms': pos_rms,
        'vel_rms': vel_rms,
        'att_rms': att_rms,
        'tilt_rms': tilt_rms,
        'roll_rms': roll_rms,
        'mean_tilt_sigma': mean_tilt_sigma,
        'mean_roll_sigma': mean_roll_sigma,
        'nees_mean': nees_mean,
        'nees_below': nees_below,
        'nees_inside': nees_inside,
        'nees_above': nees_above,
        'chi2_low': chi2_low,
        'chi2_high': chi2_high,
        'nees_pos_mean': nees_pos_mean,
        'nees_vel_mean': nees_vel_mean,
        'nees_att_mean': nees_att_mean,
        'nees_ba_mean': nees_ba_mean,
        'nees_bg_mean': nees_bg_mean,
    }


def check_noise_consistency(sensor_config: SensorConfig, mekf_config: MEKFConfig):
    """Print side-by-side noise comparison."""
    print("\n" + "=" * 70)
    print("NOISE CONSISTENCY CHECK (using actual IMU dt = 0.002s = 500 Hz)")
    print("=" * 70)

    dt_imu = 0.002  # Actual IMU rate (500 Hz)
    dt_gnss = 1.0 / sensor_config.gnss_rate
    dt_radar = 1.0 / sensor_config.radar_rate

    print(f"\n{'Parameter':<35} {'sensors.py (discrete)':<25} {'mekf15.py (continuous Qc/R)':<25} {'Match'}")
    print("-" * 110)

    # IMU accel noise
    sigma_a_disc = sensor_config.accel_noise / np.sqrt(dt_imu)
    sigma_a_cont = mekf_config.sigma_a
    expected_a_disc = sigma_a_cont / np.sqrt(dt_imu)
    match_a = "✓" if abs(sigma_a_disc - expected_a_disc) < 1e-10 else "✗"
    print(f"{'Accel noise density (m/s^2/√Hz)':<35} {f'{sigma_a_cont:.6f}':<25} {f'{sigma_a_cont:.6f}':<25} {match_a}")
    print(f"{'Accel discrete sigma (m/s^2)':<35} {f'{sigma_a_disc:.6f}':<25} {f'{expected_a_disc:.6f}':<25} {match_a}")

    # IMU gyro noise
    sigma_g_disc = sensor_config.gyro_noise / np.sqrt(dt_imu)
    sigma_g_cont = mekf_config.sigma_g
    expected_g_disc = sigma_g_cont / np.sqrt(dt_imu)
    match_g = "✓" if abs(sigma_g_disc - expected_g_disc) < 1e-10 else "✗"
    print(f"{'Gyro noise density (rad/s/√Hz)':<35} {f'{sigma_g_cont:.6f}':<25} {f'{sigma_g_cont:.6f}':<25} {match_g}")
    print(f"{'Gyro discrete sigma (rad/s)':<35} {f'{sigma_g_disc:.6f}':<25} {f'{expected_g_disc:.6f}':<25} {match_g}")

    # Accel bias RW
    sigma_ba_disc = sensor_config.accel_bias_rw * np.sqrt(dt_imu)
    sigma_ba_cont = mekf_config.sigma_ba
    expected_ba_disc = sigma_ba_cont * np.sqrt(dt_imu)
    match_ba = "✓" if abs(sigma_ba_disc - expected_ba_disc) < 1e-10 else "✗"
    print(f"{'Accel bias RW (m/s^2/√s)':<35} {f'{sigma_ba_cont:.6f}':<25} {f'{sigma_ba_cont:.6f}':<25} {match_ba}")
    print(f"{'Accel bias discrete sigma (m/s^2)':<35} {f'{sigma_ba_disc:.6f}':<25} {f'{expected_ba_disc:.6f}':<25} {match_ba}")

    # Gyro bias RW
    sigma_bg_disc = sensor_config.gyro_bias_rw * np.sqrt(dt_imu)
    sigma_bg_cont = mekf_config.sigma_bg
    expected_bg_disc = sigma_bg_cont * np.sqrt(dt_imu)
    match_bg = "✓" if abs(sigma_bg_disc - expected_bg_disc) < 1e-10 else "✗"
    print(f"{'Gyro bias RW (rad/s/√s)':<35} {f'{sigma_bg_cont:.6f}':<25} {f'{sigma_bg_cont:.6f}':<25} {match_bg}")
    print(f"{'Gyro bias discrete sigma (rad/s)':<35} {f'{sigma_bg_disc:.6f}':<25} {f'{expected_bg_disc:.6f}':<25} {match_bg}")

    # GNSS position noise
    match_gnss_pos = "✓" if abs(sensor_config.gnss_pos_noise - mekf_config.gnss_pos_std) < 1e-10 else "✗"
    print(f"{'GNSS pos noise (m)':<35} {f'{sensor_config.gnss_pos_noise:.6f}':<25} {f'{mekf_config.gnss_pos_std:.6f}':<25} {match_gnss_pos}")

    # GNSS velocity noise
    match_gnss_vel = "✓" if abs(sensor_config.gnss_vel_noise - mekf_config.gnss_vel_std) < 1e-10 else "✗"
    print(f"{'GNSS vel noise (m/s)':<35} {f'{sensor_config.gnss_vel_noise:.6f}':<25} {f'{mekf_config.gnss_vel_std:.6f}':<25} {match_gnss_vel}")

    # Radar noise
    match_radar = "✓" if abs(sensor_config.radar_noise - mekf_config.radar_std) < 1e-10 else "✗"
    print(f"{'Radar noise (m)':<35} {f'{sensor_config.radar_noise:.6f}':<25} {f'{mekf_config.radar_std:.6f}':<25} {match_radar}")

    print("=" * 70)


def show(tag, m):
    print(f"  {tag}: NEES {m['nees_mean']:6.1f} | pos {m['nees_pos_mean']:5.2f}  vel {m['nees_vel_mean']:5.2f}"
          f"  att {m['nees_att_mean']:5.2f}  ba {m['nees_ba_mean']:5.2f}  bg {m['nees_bg_mean']:5.2f}"
          f" | tilt rms {m['tilt_rms']:.3f} vs 1sig {m['mean_tilt_sigma']:.3f} deg")


def main():
    # Load config
    cfg = load_config()
    sensor_config = cfg.sensors
    mekf_config = MEKFConfig.from_sensor_config(sensor_config)

    print("=" * 70)
    print("Step 11: MEKF15 Offline Validation (10 seeds)")
    print("=" * 70)

    # 1. Run simulation with truth logging at 500 Hz
    print("\n[1/5] Running simulate_landing(truth_log=True, truth_log_hz=500, seed=0)...")
    result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)

    if result.truth_log is None:
        print("ERROR: No truth log returned")
        return 1

    truth_log = result.truth_log
    print(f"    Simulation complete: t_final={result.contact_time:.1f}s, passed={result.passed}")
    # Fix: use full log for rate calculation
    t_full = truth_log['t']
    print(f"    Truth log: {len(t_full)} samples at {len(t_full) / (t_full[-1] - t_full[0]):.1f} Hz")

    # 2. Generate sensor data for each seed and run MEKF
    print("\n[2/5] Running 10 seeds (sensor seed s, init seed s+1000)...")
    all_metrics = []
    for s in range(10):
        imu_meas, gnss_meas, radar_meas, true_bias_history = generate_sensor_data(truth_log, sensor_config, seed=s)
        (t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist) = run_mekf_offline(
            imu_meas, gnss_meas, radar_meas, sensor_config, truth_log, true_bias_history, seed=s)
        m = compute_metrics(t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist, truth_log, sensor_config, true_bias_history)
        all_metrics.append(m)
        show(f"seed {s}", m)

    # 3. Aggregate NEES across seeds
    print("\n[3/5] Aggregating NEES over 10 seeds...")
    M = len(all_metrics)
    # For chi2 band with M runs, dof = M * 15
    chi2_low_M = chi2.ppf(0.025, M * 15) / M
    chi2_high_M = chi2.ppf(0.975, M * 15) / M

    nees_means = [m['nees_mean'] for m in all_metrics]
    nees_avg = np.mean(nees_means)
    print(f"    NEES per seed: {[f'{n:.1f}' for n in nees_means]}")
    print(f"    NEES mean over {M} seeds: {nees_avg:.2f} (expected 15)")
    print(f"    M*15 dof chi2 band [{chi2_low_M:.2f}, {chi2_high_M:.2f}]")

    # Per-block averages
    block_names = ['pos', 'vel', 'att', 'ba', 'bg']
    block_keys = ['nees_pos_mean', 'nees_vel_mean', 'nees_att_mean', 'nees_ba_mean', 'nees_bg_mean']
    block_pass = True
    print("\n    Per-block NEES averages (expected 3):")
    for name, key in zip(block_names, block_keys):
        block_vals = [m[key] for m in all_metrics]
        block_avg = np.mean(block_vals)
        ratio = block_avg / 3.0
        status = "PASS" if 0.7 <= ratio <= 1.3 else "FAIL"
        if status == "FAIL":
            block_pass = False
        print(f"      {name:4s}: mean={block_avg:.3f}, ratio={ratio:.3f} [{status}]")

    # Overall NEES pass
    nees_pass = chi2_low_M <= nees_avg <= chi2_high_M
    print(f"\n    Overall NEES: {'PASS' if nees_pass else 'FAIL'} ({nees_avg:.2f} in [{chi2_low_M:.2f}, {chi2_high_M:.2f}])")
    print(f"    All blocks: {'PASS' if block_pass else 'FAIL'}")

    # 4. Print single-seed detailed tables (seed 0)
    print("\n[4/5] Detailed metrics for seed 0:")
    m = all_metrics[0]
    print("\n" + "=" * 70)
    print("RMS ERRORS (t >= 5.0 s)")
    print("=" * 70)
    print(f"{'Metric':<30} {'Value':<15} {'Unit'}")
    print("-" * 70)
    print(f"{'Position RMS':<30} {m['pos_rms']:<15.3f} {'m'}")
    print(f"{'Velocity RMS':<30} {m['vel_rms']:<15.3f} {'m/s'}")
    print(f"{'Attitude RMS (total)':<30} {m['att_rms']:<15.3f} {'deg'}")
    print(f"{'  Tilt RMS':<30} {m['tilt_rms']:<15.3f} {'deg'}")
    print(f"{'  Roll RMS':<30} {m['roll_rms']:<15.3f} {'deg'}")
    print(f"{'Filter mean 1-sigma tilt':<30} {m['mean_tilt_sigma']:<15.3f} {'deg'}")
    print(f"{'Filter mean 1-sigma roll':<30} {m['mean_roll_sigma']:<15.3f} {'deg'}")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("NEES STATISTICS (t >= 5.0 s, dof=15)")
    print("=" * 70)
    print(f"{'Metric':<35} {'Value':<15}")
    print("-" * 70)
    print(f"{'NEES mean':<35} {m['nees_mean']:<15.3f}")
    print(f"{'  Expected (dof)':<35} {'15.000':<15}")
    print(f"{'% below chi2 band':<35} {m['nees_below']:<15.1f}")
    print(f"{'% inside chi2 band':<35} {m['nees_inside']:<15.1f}")
    print(f"{'% above chi2 band':<35} {m['nees_above']:<15.1f}")
    print(f"{'  chi2 2.5% (lower)':<35} {m['chi2_low']:<15.3f}")
    print(f"{'  chi2 97.5% (upper)':<35} {m['chi2_high']:<15.3f}")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("NEES PER BLOCK (each dof=3, expected mean=3)")
    print("=" * 70)
    print(f"{'Block':<20} {'Mean NEES':<15} {'Expected':<15} {'Ratio'}")
    print("-" * 70)
    print(f"{'Position (3)':<20} {m['nees_pos_mean']:<15.3f} {'3.000':<15} {m['nees_pos_mean']/3.0:.3f}")
    print(f"{'Velocity (3)':<20} {m['nees_vel_mean']:<15.3f} {'3.000':<15} {m['nees_vel_mean']/3.0:.3f}")
    print(f"{'Attitude (3)':<20} {m['nees_att_mean']:<15.3f} {'3.000':<15} {m['nees_att_mean']/3.0:.3f}")
    print(f"{'Accel bias (3)':<20} {m['nees_ba_mean']:<15.3f} {'3.000':<15} {m['nees_ba_mean']/3.0:.3f}")
    print(f"{'Gyro bias (3)':<20} {m['nees_bg_mean']:<15.3f} {'3.000':<15} {m['nees_bg_mean']/3.0:.3f}")
    print("=" * 70)

    # 5. Noise consistency check
    print("\n[5/5] Noise consistency check:")
    check_noise_consistency(sensor_config, mekf_config)

    # Final summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if nees_pass and block_pass:
        print("RESULT: PASS - MEKF is consistent")
        return 0
    else:
        print("RESULT: FAIL - MEKF inconsistency detected")
        return 1


if __name__ == "__main__":
    exit(main())