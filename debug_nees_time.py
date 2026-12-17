"""
Check NEES evolution over time for gyro bias and attitude
"""
import numpy as np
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

sensor_config = cfg.sensors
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
mekf = create_mekf15(sensor_config)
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

# Build true bias lookup
true_ba_dict = {}
true_bg_dict = {}
for t, ba, bg in true_bias_history:
    true_ba_dict[round(t, 6)] = ba
    true_bg_dict[round(t, 6)] = bg

# Track NEES over time
time_points = []
nees_bg_list = []
nees_att_list = []
nees_vel_list = []
p_bg_diag = []
db_g_norm = []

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

    if t >= 5.0 and t % 5.0 < 0.002:  # every 5 seconds
        idx = np.argmin(np.abs(t_truth - t))

        dv = v_I_truth[idx] - state.v_I

        qe = state.q_IB
        qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
        dqe = quat_mul(qe_conj, q_truth[idx])
        if dqe[0] < 0:
            dqe = -dqe
        dtheta = 2.0 * dqe[1:]

        t_key = round(t, 6)
        true_bg = true_bg_dict.get(t_key, np.zeros(3))
        db_g = true_bg - state.b_g

        P = state.P
        try:
            nees_bg = db_g @ np.linalg.inv(P[12:15, 12:15]) @ db_g
            nees_att = dtheta @ np.linalg.inv(P[6:9, 6:9]) @ dtheta
            nees_vel = dv @ np.linalg.inv(P[3:6, 3:6]) @ dv

            time_points.append(t)
            nees_bg_list.append(nees_bg)
            nees_att_list.append(nees_att)
            nees_vel_list.append(nees_vel)
            p_bg_diag.append(np.diag(P[12:15, 12:15]))
            db_g_norm.append(np.linalg.norm(db_g))
        except np.linalg.LinAlgError:
            pass

print("Time    NEES_bg   NEES_att  NEES_vel  P_bg_diag(avg)  |db_g|")
for i in range(len(time_points)):
    print(f"{time_points[i]:.1f}  {nees_bg_list[i]:.2f}  {nees_att_list[i]:.2f}  {nees_vel_list[i]:.2f}  {np.mean(p_bg_diag[i]):.2e}  {db_g_norm[i]:.2e}")

# Also check the initial error
print(f"\nInitial dx0[12:15] (gyro bias error): {dx0[12:15]}")
print(f"Initial db_g (true_bg - est_bg) = dx0[12:15]: {dx0[12:15]}")
print(f"True bg at t=0.002: {bg_t}")
print(f"Filter bg_est at t=0.002: {bg_t - dx0[12:15]}")
print(f"P0_bg std: {np.sqrt(1e-6):.2e}")
print(f"dx0_bg std: {np.std(dx0[12:15]):.2e}")