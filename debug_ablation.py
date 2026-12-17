"""
Turn on one noise source at a time and report block NEES for each.
"""
import numpy as np
from scipy.stats import chi2
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize, quat_conj

cfg = load_config()
result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
truth_log = result.truth_log

t_truth = truth_log['t']
r_I_truth = truth_log['r_I']
v_I_truth = truth_log['v_I']
q_truth = truth_log['q']
omega_B_truth = truth_log['omega_B']
a_I_truth = truth_log['a_I']

# Filter config (nominal noise)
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

# Test cases: one noise source at a time
test_cases = [
    ("Gyro noise only", {"gyro_noise": cfg.sensors.gyro_noise}),
    ("Gyro bias RW only", {"gyro_bias_rw": cfg.sensors.gyro_bias_rw}),
    ("Accel noise only", {"accel_noise": cfg.sensors.accel_noise}),
    ("Accel bias RW only", {"accel_bias_rw": cfg.sensors.accel_bias_rw}),
    ("GNSS noise only", {"gnss_pos_noise": cfg.sensors.gnss_pos_noise, "gnss_vel_noise": cfg.sensors.gnss_vel_noise}),
    ("Radar noise only", {"radar_noise": cfg.sensors.radar_noise}),
    ("All nominal", {}),  # baseline
]

results = {}

for name, mods in test_cases:
    print(f"\nTesting: {name}...")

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

    # Generate sensor data
    suite = SensorSuite(sensor_config, seed=0)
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

    # Run MEKF with FIX 1 initialization
    mekf = create_mekf15(filter_config)
    rng = np.random.default_rng(0 + 1000)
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

    t_hist = np.array(t_hist)
    r_est = np.array(r_est)
    v_est = np.array(v_est)
    q_est = np.array(q_est)
    b_a_est = np.array(b_a_est)
    b_g_est = np.array(b_g_est)
    P_hist = np.array(P_hist)

    # Build true bias lookup
    true_ba_dict = {}
    true_bg_dict = {}
    for t, ba, bg in true_bias_history:
        true_ba_dict[round(t, 6)] = ba
        true_bg_dict[round(t, 6)] = bg

    # Compute NEES per block
    nees_pos = []
    nees_vel = []
    nees_att = []
    nees_ba = []
    nees_bg = []

    for i, t in enumerate(t_hist):
        if t < 5.0:
            continue
        idx = np.argmin(np.abs(t_truth - t))

        dr = r_I_truth[idx] - r_est[i]
        dv = v_I_truth[idx] - v_est[i]

        qe = q_est[i]
        qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
        dqe = quat_mul(qe_conj, q_truth[idx])
        if dqe[0] < 0:
            dqe = -dqe
        dtheta = 2.0 * dqe[1:]

        t_key = round(t, 6)
        true_ba = true_ba_dict.get(t_key, np.zeros(3))
        true_bg = true_bg_dict.get(t_key, np.zeros(3))
        db_a = true_ba - b_a_est[i]
        db_g = true_bg - b_g_est[i]

        P = P_hist[i]
        try:
            nees_pos.append(dr @ np.linalg.inv(P[0:3, 0:3]) @ dr)
            nees_vel.append(dv @ np.linalg.inv(P[3:6, 3:6]) @ dv)
            nees_att.append(dtheta @ np.linalg.inv(P[6:9, 6:9]) @ dtheta)
            nees_ba.append(db_a @ np.linalg.inv(P[9:12, 9:12]) @ db_a)
            nees_bg.append(db_g @ np.linalg.inv(P[12:15, 12:15]) @ db_g)
        except np.linalg.LinAlgError:
            pass

    results[name] = {
        'pos': np.mean(nees_pos) if nees_pos else 0,
        'vel': np.mean(nees_vel) if nees_vel else 0,
        'att': np.mean(nees_att) if nees_att else 0,
        'ba': np.mean(nees_ba) if nees_ba else 0,
        'bg': np.mean(nees_bg) if nees_bg else 0,
    }

    print(f"  NEES: pos={results[name]['pos']:.3f}, vel={results[name]['vel']:.3f}, att={results[name]['att']:.3f}, ba={results[name]['ba']:.3f}, bg={results[name]['bg']:.3f}")

# Print summary table
print("\n" + "="*90)
print("ABLATION STUDY: Per-block NEES (expected=3) for Each Noise Source")
print("="*90)
print(f"{'Noise Source':<25} {'Pos':>8} {'Vel':>8} {'Att':>8} {'AccBias':>10} {'GyroBias':>10}")
print("-"*90)
for name, r in results.items():
    print(f"{name:<25} {r['pos']:>8.3f} {r['vel']:>8.3f} {r['att']:>8.3f} {r['ba']:>10.3f} {r['bg']:>10.3f}")
print("="*90)

# Ratios
print("\nNEES RATIOS (actual/expected):")
print(f"{'Noise Source':<25} {'Pos':>8} {'Vel':>8} {'Att':>8} {'AccBias':>10} {'GyroBias':>10}")
print("-"*90)
for name, r in results.items():
    print(f"{name:<25} {r['pos']/3:>8.3f} {r['vel']/3:>8.3f} {r['att']/3:>8.3f} {r['ba']/3:>10.3f} {r['bg']/3:>10.3f}")
print("="*90)