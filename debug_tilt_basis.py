"""
Check whether "Tilt RMS" is a 2-axis norm while "Filter mean 1-sigma tilt" is per-axis;
report both on the same basis.
"""
import numpy as np
from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize, quat_conj

cfg = load_config()
result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
truth_log = result.truth_log

sensor_config = cfg.sensors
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

t_hist = []
r_est = []
v_est = []
q_est = []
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
    P_hist.append(state.P.copy())

t_hist = np.array(t_hist)
r_est = np.array(r_est)
v_est = np.array(v_est)
q_est = np.array(q_est)
P_hist = np.array(P_hist)

# Compute metrics after t=5s
tilt_err = []
roll_err = []
tilt_sigma = []
roll_sigma = []

# Also compute per-axis tilt components
tilt_y_err = []  # tilt about y-axis (pitch)
tilt_z_err = []  # tilt about z-axis (yaw)
tilt_y_sigma = []
tilt_z_sigma = []

for i, t in enumerate(t_hist):
    if t < 5.0:
        continue
    idx = np.argmin(np.abs(t_truth - t))

    # Attitude error
    qe = q_est[i]
    qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
    dqe = quat_mul(qe_conj, q_truth[idx])
    if dqe[0] < 0:
        dqe = -dqe
    dtheta = 2.0 * dqe[1:]

    # Tilt = sqrt(dtheta_y^2 + dtheta_z^2) = 2-axis norm (pitch, yaw)
    # Roll = |dtheta_x| (rotation about x/thrust axis)
    tilt = np.sqrt(dtheta[1]**2 + dtheta[2]**2)
    roll = abs(dtheta[0])
    tilt_err.append(np.degrees(tilt))
    roll_err.append(np.degrees(roll))
    tilt_y_err.append(np.degrees(abs(dtheta[1])))
    tilt_z_err.append(np.degrees(abs(dtheta[2])))

    # Filter 1-sigma from covariance
    P = P_hist[i]
    P_att = P[6:9, 6:9]
    # Tilt variance = var(dtheta_y) + var(dtheta_z)
    tilt_var = P_att[1, 1] + P_att[2, 2]
    # Roll variance = var(dtheta_x)
    roll_var = P_att[0, 0]
    tilt_sigma.append(np.degrees(np.sqrt(tilt_var)))
    roll_sigma.append(np.degrees(np.sqrt(roll_var)))
    # Per-axis sigmas
    tilt_y_sigma.append(np.degrees(np.sqrt(P_att[1, 1])))
    tilt_z_sigma.append(np.degrees(np.sqrt(P_att[2, 2])))

tilt_err = np.array(tilt_err)
roll_err = np.array(roll_err)
tilt_y_err = np.array(tilt_y_err)
tilt_z_err = np.array(tilt_z_err)
tilt_sigma = np.array(tilt_sigma)
roll_sigma = np.array(roll_sigma)
tilt_y_sigma = np.array(tilt_y_sigma)
tilt_z_sigma = np.array(tilt_z_sigma)

print("=== TILT/ROLL ERROR BASIS COMPARISON (t >= 5s) ===")
print(f"\nTilt (2-axis norm sqrt(dtheta_y^2 + dtheta_z^2)):")
print(f"  RMS: {np.sqrt(np.mean(tilt_err**2)):.4f} deg")
print(f"  Mean 1-sigma: {np.mean(tilt_sigma):.4f} deg")
print(f"  Ratio RMS/sigma: {np.sqrt(np.mean(tilt_err**2))/np.mean(tilt_sigma):.3f}")

print(f"\nRoll (1-axis |dtheta_x|):")
print(f"  RMS: {np.sqrt(np.mean(roll_err**2)):.4f} deg")
print(f"  Mean 1-sigma: {np.mean(roll_sigma):.4f} deg")
print(f"  Ratio RMS/sigma: {np.sqrt(np.mean(roll_err**2))/np.mean(roll_sigma):.3f}")

print(f"\nTilt components (per-axis):")
print(f"  Tilt Y (pitch) RMS: {np.sqrt(np.mean(tilt_y_err**2)):.4f} deg")
print(f"  Tilt Y sigma: {np.mean(tilt_y_sigma):.4f} deg")
print(f"  Ratio: {np.sqrt(np.mean(tilt_y_err**2))/np.mean(tilt_y_sigma):.3f}")
print(f"  Tilt Z (yaw) RMS: {np.sqrt(np.mean(tilt_z_err**2)):.4f} deg")
print(f"  Tilt Z sigma: {np.mean(tilt_z_sigma):.4f} deg")
print(f"  Ratio: {np.sqrt(np.mean(tilt_z_err**2))/np.mean(tilt_z_sigma):.3f}")

# What the current code reports:
print(f"\n=== CURRENT CODE REPORTS ===")
print(f"  Tilt RMS (2-axis norm): {np.sqrt(np.mean(tilt_err**2)):.3f} deg")
print(f"  Filter mean 1-sigma tilt: {np.mean(tilt_sigma):.3f} deg")
print(f"  Roll RMS (1-axis): {np.sqrt(np.mean(roll_err**2)):.3f} deg")
print(f"  Filter mean 1-sigma roll: {np.mean(roll_sigma):.3f} deg")

print(f"\n=== IF BOTH ON SAME BASIS (2-axis for tilt) ===")
print(f"  Filter mean 1-sigma tilt (2-axis): {np.mean(tilt_sigma):.3f} deg")
print(f"  Tilt RMS (2-axis): {np.sqrt(np.mean(tilt_err**2)):.3f} deg")
print(f"  Overconfident by factor: {np.mean(tilt_sigma)/np.sqrt(np.mean(tilt_err**2)):.3f}x")

print(f"\n=== IF BOTH ON SAME BASIS (per-axis for tilt) ===")
print(f"  Filter mean 1-sigma tilt Y: {np.mean(tilt_y_sigma):.3f} deg")
print(f"  Tilt Y RMS: {np.sqrt(np.mean(tilt_y_err**2)):.3f} deg")
print(f"  Filter mean 1-sigma tilt Z: {np.mean(tilt_z_sigma):.3f} deg")
print(f"  Tilt Z RMS: {np.sqrt(np.mean(tilt_z_err**2)):.3f} deg")