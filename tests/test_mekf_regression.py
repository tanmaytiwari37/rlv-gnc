"""
Regression test for MEKF15 consistency.

Perfect sensors + zero initial error -> max position error < 0.01 m over flight.
3-seed NEES mean between 8 and 25.
"""

import numpy as np
import pytest
from scipy.stats import chi2

from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.core.quaternion import quat_mul, quat_normalize, quat_to_dcm


def generate_sensor_data(truth_log: dict, sensor_config: SensorConfig, seed: int = 0):
    """Generate IMU, GNSS, and radar measurements from truth trajectory."""
    suite = SensorSuite(sensor_config, seed=seed)

    t_truth = truth_log['t']
    r_I_truth = truth_log['r_I']
    v_I_truth = truth_log['v_I']
    q_truth = truth_log['q']
    omega_B_truth = truth_log['omega_B']
    a_I_truth = truth_log['a_I']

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


def run_mekf_offline(imu_meas, gnss_meas, radar_meas, sensor_config: SensorConfig,
                     truth_log, true_bias_history, seed=0, init_scale=1.0):
    """Run MEKF15 offline over sensor data with corrected timing."""
    from rlv_gnc.core.quaternion import quat_mul, quat_normalize

    mekf = create_mekf15(sensor_config)
    rng = np.random.default_rng(seed + 1000)
    P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
    dx0 = init_scale * rng.multivariate_normal(np.zeros(15), P0)
    r_t, v_t, q_t = truth_log['r_I'][0], truth_log['v_I'][0], truth_log['q'][0]
    _, ba_t, bg_t = true_bias_history[0]
    dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
    dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
    q0 = quat_normalize(quat_mul(q_t, dq_conj))
    state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0.copy(),
                            b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])

    gnss_dict = {m.t: m for m in gnss_meas}
    radar_dict = {m.t: m for m in radar_meas}

    t_hist = []
    r_est = []
    v_est = []
    q_est = []
    b_a_est = []
    b_g_est = []
    P_hist = []

    for k in range(1, len(imu_meas)):
        dt = imu_meas[k].t - imu_meas[k-1].t
        state = mekf.predict(state, imu_meas[k-1].accel, imu_meas[k-1].gyro, dt)
        t = imu_meas[k].t

        gnss = gnss_dict.get(t)
        radar = radar_dict.get(t)

        if gnss:
            state = mekf.update_gnss_pos(state, gnss.pos)
            state = mekf.update_gnss_vel(state, gnss.vel)

        if radar:
            state = mekf.update_radar(state, radar.altitude)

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


def compute_metrics(t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist,
                    truth_log, sensor_config, true_bias_history=None):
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
    tilt_err = []
    nees_vals = []
    nees_pos = []
    nees_vel = []
    nees_att = []
    nees_ba = []
    nees_bg = []

    CONJ = np.array([1.0, -1.0, -1.0, -1.0])

    for i, t in enumerate(t_hist):
        if t < 5.0:
            continue

        idx = np.argmin(np.abs(t_truth - t))

        dr = r_truth[idx] - r_est[i]
        pos_err.append(np.linalg.norm(dr))

        dv = v_truth[idx] - v_est[i]
        vel_err.append(np.linalg.norm(dv))

        # Attitude split: TILT = angle between body x-axes
        C_true = quat_to_dcm(q_truth[idx])
        C_est = quat_to_dcm(q_est[i])
        x_true = C_true[:, 0]
        x_est = C_est[:, 0]
        cos_tilt = np.clip(np.dot(x_true, x_est), -1.0, 1.0)
        tilt = np.degrees(np.arccos(cos_tilt))
        tilt_err.append(tilt)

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

            qe = q_est[i]
            qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
            dqe = quat_mul(qe_conj, q_truth[idx])
            if dqe[0] < 0:
                dqe = -dqe
            dtheta = 2.0 * dqe[1:]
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
    max_pos_err = np.max(pos_err) if pos_err else 0.0
    tilt_rms = np.sqrt(np.mean(np.array(tilt_err)**2)) if tilt_err else 0.0

    nees_vals = np.array(nees_vals)
    nees_mean = np.mean(nees_vals) if len(nees_vals) > 0 else 0.0
    nees_pos_mean = np.mean(nees_pos) if nees_pos else 0.0
    nees_vel_mean = np.mean(nees_vel) if nees_vel else 0.0
    nees_att_mean = np.mean(nees_att) if nees_att else 0.0
    nees_ba_mean = np.mean(nees_ba) if nees_ba else 0.0
    nees_bg_mean = np.mean(nees_bg) if nees_bg else 0.0

    return {
        'pos_rms': pos_rms,
        'vel_rms': vel_rms,
        'max_pos_err': max_pos_err,
        'tilt_rms': tilt_rms,
        'nees_mean': nees_mean,
        'nees_pos_mean': nees_pos_mean,
        'nees_vel_mean': nees_vel_mean,
        'nees_att_mean': nees_att_mean,
        'nees_ba_mean': nees_ba_mean,
        'nees_bg_mean': nees_bg_mean,
    }


def test_mekf_perfect_sensors_zero_init():
    """Perfect sensors + zero initial error -> max position error < 0.01 m.

    Matches check_filter_model.py: filter uses nominal config (expecting noise),
    sensor data generated with zero noise config.
    """
    cfg = load_config()
    nom = cfg.sensors
    zero = SensorConfig(
        imu_rate=nom.imu_rate,
        accel_noise=0.0, gyro_noise=0.0,
        accel_bias_rw=0.0, gyro_bias_rw=0.0,
        gnss_rate=nom.gnss_rate, gnss_pos_noise=0.0, gnss_vel_noise=0.0,
        radar_rate=nom.radar_rate, radar_noise=0.0
    )

    result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
    assert result.truth_log is not None
    truth_log = result.truth_log

    # Generate sensor data with zero noise
    imu_meas, gnss_meas, radar_meas, true_bias_history = generate_sensor_data(truth_log, zero, seed=0)
    # Run filter with NOMINAL config (expecting noise) - matches check_filter_model.py
    t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist = run_mekf_offline(
        imu_meas, gnss_meas, radar_meas, nom, truth_log, true_bias_history, seed=0, init_scale=0.0)

    # Interpolate truth at MEKF times
    t_truth = truth_log['t']
    r_truth = truth_log['r_I']
    max_pos_err = 0.0
    for i, t in enumerate(t_hist):
        idx = np.argmin(np.abs(t_truth - t))
        dr = r_truth[idx] - r_est[i]
        max_pos_err = max(max_pos_err, np.linalg.norm(dr))

    # With perfect sensors and zero initial error, max position error should be very small
    assert max_pos_err < 0.01, f"Max position error {max_pos_err:.6f} m >= 0.01 m"


def test_mekf_3seed_nees():
    """3-seed NEES mean between 8 and 25 with NOMINAL (noisy) sensors.

    Matches check_filter_model.py TEST C: nominal noisy sensors.
    """
    cfg = load_config()
    nom = cfg.sensors

    result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
    assert result.truth_log is not None
    truth_log = result.truth_log

    nees_means = []
    for s in range(3):
        # Generate sensor data with NOMINAL (noisy) config
        imu_meas, gnss_meas, radar_meas, true_bias_history = generate_sensor_data(truth_log, nom, seed=s)
        # Run filter with NOMINAL config - matches check_filter_model.py TEST C
        t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist = run_mekf_offline(
            imu_meas, gnss_meas, radar_meas, nom, truth_log, true_bias_history, seed=s, init_scale=1.0)
        m = compute_metrics(t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist,
                            truth_log, nom, true_bias_history)
        nees_means.append(m['nees_mean'])

    nees_avg = np.mean(nees_means)
    print(f"3-seed NEES means: {[f'{n:.1f}' for n in nees_means]}")
    print(f"Average NEES: {nees_avg:.2f}")

    # With nominal sensors, NEES should be around 15
    assert 8 < nees_avg < 25, f"3-seed NEES mean {nees_avg:.2f} not in [8, 25]"


if __name__ == "__main__":
    test_mekf_perfect_sensors_zero_init()
    print("test_mekf_perfect_sensors_zero_init passed")
    test_mekf_3seed_nees()
    print("test_mekf_3seed_nees passed")