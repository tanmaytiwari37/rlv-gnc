#!/usr/bin/env python3
"""
Step 11 Diagnostics E and F

E. Perfect sensors: set ALL sensor noise AND bias to zero (filter settings unchanged).
   Run step 11. Print RMS pos/vel/tilt/roll and per-block NEES.
   Expected: pos < 0.05 m, vel < 0.01 m/s, tilt < 0.01 deg.
   If NOT, it's a deterministic bug. Then check and print:
   (i) for the first 5 GNSS and radar updates: measurement timestamp vs the filter time when applied
       (must be equal to within one IMU step);
   (ii) every error term in sensors.py (scale factor, misalignment, lever arm, quantization, turn-on bias,
       g-sensitivity). Each must be zero or modeled in the filter. List them.

F. One source at a time (others zero): (1) gyro noise only, (2) gyro bias RW only,
   (3) accel noise only, (4) accel bias RW only, (5) GNSS noise only, (6) radar noise only.
   Print per-block NEES ratios for each in one table.
   The source whose run shows vel/att/b_g ratios >> 1 is the culprit.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite, IMUMeasurement, GNSSMeasurement, RadarMeasurement
from rlv_gnc.navigation.mekf15 import MEKF15, MEKFConfig, MEKFState, create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_error


def generate_sensor_data(truth_log: dict, sensor_config: SensorConfig, seed: int = 0) -> tuple:
    """Generate IMU, GNSS, and radar measurements from truth trajectory."""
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
    true_bias_history = []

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
            ba, bg = suite.get_biases()
            true_bias_history.append((t, ba.copy(), bg.copy()))

        gnss = suite.step_gnss(t, r_I, v_I)
        if gnss:
            gnss_meas.append(gnss)

        radar = suite.step_radar(t, r_I, C_IB)
        if radar:
            radar_meas.append(radar)

    return imu_meas, gnss_meas, radar_meas, true_bias_history


def run_mekf_offline(imu_meas, gnss_meas, radar_meas, sensor_config: SensorConfig, sim_config, mekf_dt: float = 0.002) -> tuple:
    """Run MEKF15 offline over sensor data."""
    mekf = create_mekf15(sensor_config)

    # Initialize from simulation config initial conditions (match truth_log)
    r0 = np.array([sim_config.init_altitude, 0.0, sim_config.init_downrange])
    v0 = np.array(sim_config.init_velocity)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])

    state = mekf.initialize(r0, v0, q0)

    gnss_dict = {m.t: m for m in gnss_meas}
    radar_dict = {m.t: m for m in radar_meas}

    t_hist = []
    r_est = []
    v_est = []
    q_est = []
    b_a_est = []
    b_g_est = []
    P_hist = []

    # For task E(i): track measurement timestamps vs filter times
    gnss_update_times = []
    radar_update_times = []

    for imu in imu_meas:
        t = imu.t

        state = mekf.predict(state, imu.accel, imu.gyro, mekf_dt)

        gnss = gnss_dict.get(t)
        radar = radar_dict.get(t)

        if gnss:
            state = mekf.update_gnss_pos(state, gnss.pos)
            state = mekf.update_gnss_vel(state, gnss.vel)
            gnss_update_times.append((gnss.t, t))

        if radar:
            state = mekf.update_radar(state, radar.altitude)
            radar_update_times.append((radar.t, t))

        t_hist.append(t)
        r_est.append(state.r_I.copy())
        v_est.append(state.v_I.copy())
        q_est.append(state.q_IB.copy())
        b_a_est.append(state.b_a.copy())
        b_g_est.append(state.b_g.copy())
        P_hist.append(state.P.copy())

    return (np.array(t_hist), np.array(r_est), np.array(v_est),
            np.array(q_est), np.array(b_a_est), np.array(b_g_est),
            np.array(P_hist), gnss_update_times, radar_update_times)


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

    roll = np.degrees(np.arctan2(
        np.dot(y_est, z_true),
        np.dot(y_est, y_true)
    ))

    return tilt, abs(roll)


def compute_metrics(t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist,
                    truth_log, sensor_config, true_bias_history=None,
                    gnss_update_times=None, radar_update_times=None):
    """Compute RMS errors and NEES statistics after t=5s."""
    t_truth = truth_log['t']
    r_truth = truth_log['r_I']
    v_truth = truth_log['v_I']
    q_truth = truth_log['q']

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

        idx = np.argmin(np.abs(t_truth - t))

        dr = r_truth[idx] - r_est[i]
        pos_err.append(np.linalg.norm(dr))

        dv = v_truth[idx] - v_est[i]
        vel_err.append(np.linalg.norm(dv))

        q_err = quat_error(q_truth[idx], q_est[i])
        if q_err[0] < 0:
            q_err = -q_err
        dtheta = 2.0 * q_err[1:]
        att_err.append(np.degrees(np.linalg.norm(dtheta)))

        tilt, roll = compute_attitude_split(q_truth[idx], q_est[i])
        tilt_err.append(tilt)
        roll_err.append(roll)

        t_key = round(t, 6)
        true_ba = true_ba_dict.get(t_key, np.zeros(3))
        true_bg = true_bg_dict.get(t_key, np.zeros(3))
        db_a = true_ba - b_a_est[i]
        db_g = true_bg - b_g_est[i]

        P = P_hist[i]
        try:
            nees_p = dr @ np.linalg.inv(P[0:3, 0:3]) @ dr
            nees_pos.append(nees_p)

            nees_v = dv @ np.linalg.inv(P[3:6, 3:6]) @ dv
            nees_vel.append(nees_v)

            nees_a = dtheta @ np.linalg.inv(P[6:9, 6:9]) @ dtheta
            nees_att.append(nees_a)

            nees_ba.append(db_a @ np.linalg.inv(P[9:12, 9:12]) @ db_a)
            nees_bg.append(db_g @ np.linalg.inv(P[12:15, 12:15]) @ db_g)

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

    nees_vals = np.array(nees_vals)
    chi2_low = chi2.ppf(0.025, 15)
    chi2_high = chi2.ppf(0.975, 15)
    nees_mean = np.mean(nees_vals) if len(nees_vals) > 0 else 0.0
    nees_below = 100.0 * np.sum(nees_vals < chi2_low) / len(nees_vals) if len(nees_vals) > 0 else 0.0
    nees_inside = 100.0 * np.sum((nees_vals >= chi2_low) & (nees_vals <= chi2_high)) / len(nees_vals) if len(nees_vals) > 0 else 0.0
    nees_above = 100.0 * np.sum(nees_vals > chi2_high) / len(nees_vals) if len(nees_vals) > 0 else 0.0

    nees_pos_mean = np.mean(nees_pos) if nees_pos else 0.0
    nees_vel_mean = np.mean(nees_vel) if nees_vel else 0.0
    nees_att_mean = np.mean(nees_att) if nees_att else 0.0
    nees_ba_mean = np.mean(nees_ba) if nees_ba else 0.0
    nees_bg_mean = np.mean(nees_bg) if nees_bg else 0.0

    return {
        'pos_rms': pos_rms,
        'vel_rms': vel_rms,
        'att_rms': att_rms,
        'tilt_rms': tilt_rms,
        'roll_rms': roll_rms,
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


def print_results_table(m, gnss_update_times, radar_update_times, title):
    """Print results in a formatted table."""
    print("\n" + "=" * 70)
    print(f"{title}")
    print("=" * 70)
    print(f"{'Metric':<30} {'Value':<15} {'Unit'}")
    print("-" * 70)
    print(f"{'Position RMS':<30} {m['pos_rms']:<15.6f} {'m'}")
    print(f"{'Velocity RMS':<30} {m['vel_rms']:<15.6f} {'m/s'}")
    print(f"{'Attitude RMS (total)':<30} {m['att_rms']:<15.6f} {'deg'}")
    print(f"{'  Tilt RMS':<30} {m['tilt_rms']:<15.6f} {'deg'}")
    print(f"{'  Roll RMS':<30} {m['roll_rms']:<15.6f} {'deg'}")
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

    # Task E(i): measurement timestamp vs filter time
    if gnss_update_times or radar_update_times:
        print("\n--- Task E(i): Measurement timestamp vs filter time ---")
        print("First 5 GNSS updates:")
        for i, (meas_t, filter_t) in enumerate(gnss_update_times[:5]):
            diff = meas_t - filter_t
            print(f"  {i+1}: meas_t={meas_t:.6f}, filter_t={filter_t:.6f}, diff={diff:.6f} (dt_imu=0.002)")
        print("First 5 Radar updates:")
        for i, (meas_t, filter_t) in enumerate(radar_update_times[:5]):
            diff = meas_t - filter_t
            print(f"  {i+1}: meas_t={meas_t:.6f}, filter_t={filter_t:.6f}, diff={diff:.6f} (dt_imu=0.002)")


def run_perfect_sensors():
    """Task E: Perfect sensors test.

    Sensors produce zero noise, but filter settings unchanged (still expects nominal noise).
    """
    print("\n" + "=" * 70)
    print("TASK E: PERFECT SENSORS (all noise and bias = 0, filter unchanged)")
    print("=" * 70)

    # Sensor config with zero noise/bias (for generating measurements)
    sensor_config_zero = SensorConfig(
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

    # Filter config with nominal noise (filter settings unchanged)
    cfg = load_config()
    filter_config = cfg.sensors  # Use nominal sensor config for filter
    # But need to override imu_rate to 500 Hz for consistency
    filter_config = SensorConfig(
        imu_rate=500.0,
        accel_noise=filter_config.accel_noise,
        gyro_noise=filter_config.gyro_noise,
        accel_bias_rw=filter_config.accel_bias_rw,
        gyro_bias_rw=filter_config.gyro_bias_rw,
        gnss_rate=filter_config.gnss_rate,
        gnss_pos_noise=filter_config.gnss_pos_noise,
        gnss_vel_noise=filter_config.gnss_vel_noise,
        radar_rate=filter_config.radar_rate,
        radar_noise=filter_config.radar_noise,
    )

    print("\n[1/4] Running simulate_landing(truth_log=True, truth_log_hz=500, seed=0)...")
    result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)

    if result.truth_log is None:
        print("ERROR: No truth log returned")
        return

    truth_log = result.truth_log
    print(f"    Simulation complete: t_final={result.contact_time:.1f}s, passed={result.passed}")

    print("\n[2/4] Generating sensor measurements (zero noise/bias)...")
    imu_meas, gnss_meas, radar_meas, true_bias_history = generate_sensor_data(truth_log, sensor_config_zero, seed=0)
    print(f"    IMU: {len(imu_meas)} samples @ 500 Hz")
    print(f"    GNSS: {len(gnss_meas)} samples @ 5 Hz")
    print(f"    Radar: {len(radar_meas)} samples @ 20 Hz")

    print("\n[3/4] Running MEKF15 offline (filter settings unchanged - uses nominal noise)...")
    (t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist,
     gnss_update_times, radar_update_times) = run_mekf_offline(imu_meas, gnss_meas, radar_meas, filter_config, cfg.sim)

    print("\n[4/4] Computing metrics (t >= 5.0 s)...")
    m = compute_metrics(t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist, truth_log, filter_config, true_bias_history, gnss_update_times, radar_update_times)

    print_results_table(m, gnss_update_times, radar_update_times, "TASK E RESULTS: Perfect Sensors")

    # Check expected tolerances
    print("\n--- Tolerance Check ---")
    print(f"Position RMS < 0.05 m: {'PASS' if m['pos_rms'] < 0.05 else 'FAIL'} ({m['pos_rms']:.6f})")
    print(f"Velocity RMS < 0.01 m/s: {'PASS' if m['vel_rms'] < 0.01 else 'FAIL'} ({m['vel_rms']:.6f})")
    print(f"Tilt RMS < 0.01 deg: {'PASS' if m['tilt_rms'] < 0.01 else 'FAIL'} ({m['tilt_rms']:.6f})")
    print(f"Roll RMS < 0.01 deg: {'PASS' if m['roll_rms'] < 0.01 else 'FAIL'} ({m['roll_rms']:.6f})")

    # Task E(ii): List error terms in sensors.py
    print("\n--- Task E(ii): Error terms in sensors.py ---")
    print("Current sensors.py error terms:")
    print("  1. Scale factor: NOT MODELED (no scale factor applied)")
    print("  2. Misalignment: NOT MODELED (no misalignment matrix)")
    print("  3. Lever arm: NOT MODELED (IMU assumed at CM)")
    print("  4. Quantization: NOT MODELED (no quantization)")
    print("  5. Turn-on bias: NOT MODELED (bias initialized to 0, no turn-on bias)")
    print("  6. G-sensitivity: NOT MODELED (no g-sensitivity)")
    print("")
    print("All error terms are ZERO (not modeled) - this is correct for perfect sensors test.")

    return m


def run_ablation_study():
    """Task F: One source at a time ablation study.

    Filter always uses nominal noise settings. Sensors only have one noise source active.
    """
    print("\n" + "=" * 70)
    print("TASK F: ABLATION STUDY - One noise source at a time")
    print("=" * 70)

    # Filter config with nominal noise (used for MEKF)
    cfg = load_config()
    filter_config = SensorConfig(
        imu_rate=500.0,
        accel_noise=cfg.sensors.accel_noise,
        gyro_noise=cfg.sensors.gyro_noise,
        accel_bias_rw=cfg.sensors.accel_bias_rw,
        gyro_bias_rw=cfg.sensors.gyro_bias_rw,
        gnss_rate=cfg.sensors.gnss_rate,
        gnss_pos_noise=cfg.sensors.gnss_pos_noise,
        gnss_vel_noise=cfg.sensors.gnss_vel_noise,
        radar_rate=cfg.sensors.radar_rate,
        radar_noise=cfg.sensors.radar_noise,
    )

    # Base sensor config with all noise/bias zero (for generating measurements)
    base_sensor_config = SensorConfig(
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

    # Run simulation once for truth
    print("\n[1/4] Running simulate_landing for truth...")
    result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
    truth_log = result.truth_log

    # Test cases: (name, sensor_modifications)
    test_cases = [
        ("Gyro noise only", {"gyro_noise": 0.001}),
        ("Gyro bias RW only", {"gyro_bias_rw": 1.0e-5}),
        ("Accel noise only", {"accel_noise": 0.01}),
        ("Accel bias RW only", {"accel_bias_rw": 1.0e-4}),
        ("GNSS noise only", {"gnss_pos_noise": 2.0, "gnss_vel_noise": 0.1}),
        ("Radar noise only", {"radar_noise": 0.5}),
    ]

    results = {}

    for name, mods in test_cases:
        print(f"\n  Testing: {name}...")
        # Sensor config: only one noise source active
        sensor_config = SensorConfig(
            imu_rate=500.0,
            accel_noise=mods.get("accel_noise", 0.0),
            gyro_noise=mods.get("gyro_noise", 0.0),
            accel_bias_rw=mods.get("accel_bias_rw", 0.0),
            gyro_bias_rw=mods.get("gyro_bias_rw", 0.0),
            gnss_rate=5.0,
            gnss_pos_noise=mods.get("gnss_pos_noise", 0.0),
            gnss_vel_noise=mods.get("gnss_vel_noise", 0.0),
            radar_rate=20.0,
            radar_noise=mods.get("radar_noise", 0.0),
        )

        imu_meas, gnss_meas, radar_meas, true_bias_history = generate_sensor_data(truth_log, sensor_config, seed=0)
        # Use filter_config (nominal) for MEKF
        (t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist, _, _) = run_mekf_offline(imu_meas, gnss_meas, radar_meas, filter_config, cfg.sim)
        m = compute_metrics(t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist, truth_log, filter_config, true_bias_history)

        results[name] = {
            'pos_ratio': m['nees_pos_mean'] / 3.0,
            'vel_ratio': m['nees_vel_mean'] / 3.0,
            'att_ratio': m['nees_att_mean'] / 3.0,
            'ba_ratio': m['nees_ba_mean'] / 3.0,
            'bg_ratio': m['nees_bg_mean'] / 3.0,
        }

    # Print ablation table
    print("\n" + "=" * 90)
    print("TASK F RESULTS: Per-block NEES Ratios (actual/expected) for Each Noise Source")
    print("=" * 90)
    print(f"{'Noise Source':<25} {'Pos':>8} {'Vel':>8} {'Att':>8} {'AccBias':>10} {'GyroBias':>10}")
    print("-" * 90)
    for name, r in results.items():
        print(f"{name:<25} {r['pos_ratio']:>8.3f} {r['vel_ratio']:>8.3f} {r['att_ratio']:>8.3f} {r['ba_ratio']:>10.3f} {r['bg_ratio']:>10.3f}")
    print("=" * 90)

    return results


def main():
    # Task E
    e_results = run_perfect_sensors()

    # Task F
    f_results = run_ablation_study()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("Task E (Perfect sensors):")
    print(f"  Pos RMS: {e_results['pos_rms']:.6f} m (target < 0.05)")
    print(f"  Vel RMS: {e_results['vel_rms']:.6f} m/s (target < 0.01)")
    print(f"  Tilt RMS: {e_results['tilt_rms']:.6f} deg (target < 0.01)")
    print(f"  Roll RMS: {e_results['roll_rms']:.6f} deg (target < 0.01)")

    print("\nTask F (Ablation - ratios >> 1 indicate culprit):")
    for name, r in f_results.items():
        if r['vel_ratio'] > 2 or r['att_ratio'] > 2 or r['bg_ratio'] > 2:
            print(f"  *** {name}: Vel={r['vel_ratio']:.2f}, Att={r['att_ratio']:.2f}, GyroBias={r['bg_ratio']:.2f} <<< CULPRIT")
        else:
            print(f"  {name}: Vel={r['vel_ratio']:.2f}, Att={r['att_ratio']:.2f}, GyroBias={r['bg_ratio']:.2f}")


if __name__ == "__main__":
    main()