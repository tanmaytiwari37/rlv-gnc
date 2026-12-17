"""
Debug the first few steps of the actual step_11_mekf.py run
"""
import numpy as np

from rlv_gnc.core.config import SensorConfig, load_config
from rlv_gnc.core.quaternion import quat_mul, quat_normalize, quat_to_dcm
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.simulation.landing_sim import simulate_landing


# Replicate the exact run_mekf_offline from step_11_mekf.py
def generate_sensor_data(truth_log: dict, sensor_config: SensorConfig, seed: int = 0):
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

def run_mekf_offline(imu_meas, gnss_meas, radar_meas, sensor_config: SensorConfig,
                     truth_log, true_bias_history, seed=0):
    mekf = create_mekf15(sensor_config)
    rng = np.random.default_rng(seed + 1000)
    P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
    dx0 = rng.multivariate_normal(np.zeros(15), P0)
    r_t, v_t, q_t = truth_log['r_I'][0], truth_log['v_I'][0], truth_log['q'][0]
    _, ba_t, bg_t = true_bias_history[0]
    dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
    dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
    q0 = quat_normalize(quat_mul(q_t, dq_conj))
    state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0,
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

    for imu in imu_meas[1:]:
        t = imu.t
        state = mekf.predict(state, imu.accel, imu.gyro, 0.002)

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

# Run
cfg = load_config()
sensor_config = cfg.sensors

result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
truth_log = result.truth_log

imu_meas, gnss_meas, radar_meas, true_bias_history = generate_sensor_data(truth_log, sensor_config, seed=0)

print(f"Truth log: {len(truth_log['t'])} samples")
print(f"  t[0] = {truth_log['t'][0]:.6f}")
print(f"  t[1] = {truth_log['t'][1]:.6f}")
print(f"  t[2] = {truth_log['t'][2]:.6f}")
print(f"IMU: {len(imu_meas)} samples")
print(f"  imu_meas[0].t = {imu_meas[0].t:.6f}")
print(f"  imu_meas[1].t = {imu_meas[1].t:.6f}")
print(f"  imu_meas[2].t = {imu_meas[2].t:.6f}")

# Run MEKF with debug
(t_hist, r_est, v_est, q_est, b_a_est, b_g_est, P_hist) = run_mekf_offline(
    imu_meas, gnss_meas, radar_meas, sensor_config, truth_log, true_bias_history, seed=0)

print(f"\nFilter t_hist (first 10): {t_hist[:10]}")
print(f"Truth t (first 10): {truth_log['t'][:10]}")

# Check first few steps
print("\n--- First 5 filter steps vs truth ---")
for i in range(5):
    t = t_hist[i]
    idx = np.argmin(np.abs(truth_log['t'] - t))
    dr = truth_log['r_I'][idx] - r_est[i]
    dv = truth_log['v_I'][idx] - v_est[i]
    print(f"Step {i}: filter_t={t:.6f}, truth_idx={idx}, truth_t={truth_log['t'][idx]:.6f}")
    print(f"  r_est = {r_est[i]}")
    print(f"  r_truth = {truth_log['r_I'][idx]}")
    print(f"  dr = {dr} (norm={np.linalg.norm(dr):.6f})")
    print(f"  v_est = {v_est[i]}")
    print(f"  v_truth = {truth_log['v_I'][idx]}")
    print(f"  dv = {dv} (norm={np.linalg.norm(dv):.6f})")