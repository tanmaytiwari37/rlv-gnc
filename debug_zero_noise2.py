"""
Zero-noise test matching the FIX 1 logic:
- Initialize from truth_log[0] + tiny P0 error
- Loop over imu_meas[1:] (filter starts at truth_log t[0] == imu_meas[0].t)
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize, quat_conj

# Load config
cfg = load_config()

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

# Run simulation
print("Running simulation with truth_log...")
result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
truth_log = result.truth_log
print(f"Truth log: {len(truth_log['t'])} samples, t[0]={truth_log['t'][0]:.3f}, t[-1]={truth_log['t'][-1]:.3f}")

# Generate zero-noise sensor data
suite = SensorSuite(sensor_config_zero, seed=0)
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

print(f"IMU: {len(imu_meas)}, GNSS: {len(gnss_meas)}, Radar: {len(radar_meas)}")
print(f"imu_meas[0].t = {imu_meas[0].t:.6f}")
print(f"imu_meas[1].t = {imu_meas[1].t:.6f}")
print(f"truth_log[0].t = {t_truth[0]:.6f}")
print(f"truth_log[1].t = {t_truth[1]:.6f}")

# Initialize MEKF at truth_log[0] with tiny P0 (standard NEES setup but tiny)
# Per FIX 1: "filter starts at truth_log t[0], which is the time of imu_meas[0]"
mekf = create_mekf15(filter_config)

# Initialize at truth + tiny error
r_t = r_I_truth[0]
v_t = v_I_truth[0]
q_t = q_truth[0]
ba_t = np.zeros(3)
bg_t = np.zeros(3)

# Tiny P0
P0 = np.diag([1e-12]*3 + [1e-12]*3 + [1e-12]*3 + [1e-12]*3 + [1e-12]*3)

# For zero-noise test, dx0 = 0 (no error)
dx0 = np.zeros(15)
dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
q0 = quat_normalize(quat_mul(q_t, dq_conj))
state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0,
                        b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])

print(f"\nFilter initialized at t={t_truth[0]:.6f}")
print(f"  r_est = {state.r_I}")
print(f"  r_truth = {r_t}")
print(f"  v_est = {state.v_I}")
print(f"  v_truth = {v_t}")

# Organize measurements by time
gnss_dict = {m.t: m for m in gnss_meas}
radar_dict = {m.t: m for m in radar_meas}

# Track errors
max_pos_err = 0.0
max_vel_err = 0.0
max_att_err = 0.0
first_diverge_idx = None

# Loop over imu_meas[1:] as per FIX 1
for i, imu in enumerate(imu_meas[1:]):
    t = imu.t

    # Predict
    state = mekf.predict(state, imu.accel, imu.gyro, 0.002)

    # Update if measurements available
    gnss = gnss_dict.get(t)
    radar = radar_dict.get(t)

    if gnss:
        state = mekf.update_gnss_pos(state, gnss.pos)
        state = mekf.update_gnss_vel(state, gnss.vel)
    if radar:
        state = mekf.update_radar(state, radar.altitude)

    # Find corresponding truth index
    idx = np.argmin(np.abs(t_truth - t))

    # Compute errors
    dr = r_I_truth[idx] - state.r_I
    dv = v_I_truth[idx] - state.v_I

    qe = state.q_IB
    qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
    dqe = quat_mul(qe_conj, q_truth[idx])
    if dqe[0] < 0:
        dqe = -dqe
    dtheta = 2.0 * dqe[1:]

    pos_err = np.linalg.norm(dr)
    vel_err = np.linalg.norm(dv)
    att_err = np.linalg.norm(dtheta)

    max_pos_err = max(max_pos_err, pos_err)
    max_vel_err = max(max_vel_err, vel_err)
    max_att_err = max(max_att_err, att_err)

    # Check for first divergence > 1e-6
    if first_diverge_idx is None and (pos_err > 1e-6 or vel_err > 1e-6 or att_err > 1e-6):
        first_diverge_idx = i
        print(f"\nFirst divergence at step {i}, t={t:.3f}:")
        print(f"  pos_err = {pos_err:.2e}")
        print(f"  vel_err = {vel_err:.2e}")
        print(f"  att_err = {np.degrees(att_err):.2e} deg")
        print(f"  dr = {dr}")
        print(f"  dv = {dv}")
        print(f"  dtheta = {dtheta}")

print(f"\nMaximum errors over full trajectory:")
print(f"  max_pos_err = {max_pos_err:.2e}")
print(f"  max_vel_err = {max_vel_err:.2e}")
print(f"  max_att_err = {np.degrees(max_att_err):.2e} deg")

if first_diverge_idx is None:
    print("\nPASS: Filter tracks truth to ~1e-6")
else:
    print(f"\nFAIL: Filter diverges from truth at step {first_diverge_idx}")

# Let's also check the first few steps in detail
print("\n--- First 5 steps detail ---")
mekf = create_mekf15(filter_config)
state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0,
                        b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])

for i, imu in enumerate(imu_meas[1:6]):
    t = imu.t
    print(f"\nStep {i}: t={t:.6f}")
    print(f"  imu.accel = {imu.accel}")
    print(f"  imu.gyro = {imu.gyro}")

    # Before predict
    idx = np.argmin(np.abs(t_truth - t))
    print(f"  Before predict: r_est={state.r_I}, r_truth={r_I_truth[idx]}")
    print(f"  Before predict: v_est={state.v_I}, v_truth={v_I_truth[idx]}")

    state = mekf.predict(state, imu.accel, imu.gyro, 0.002)

    # After predict
    idx = np.argmin(np.abs(t_truth - t))
    print(f"  After predict:  r_est={state.r_I}, r_truth={r_I_truth[idx]}")
    print(f"  After predict:  v_est={state.v_I}, v_truth={v_I_truth[idx]}")

    # Check what the IMU measurement represents
    print(f"  C_IB @ imu.accel = {quat_to_dcm(state.q_IB) @ imu.accel}")
    print(f"  gravity_I = {np.array([-9.81, 0.0, 0.0])}")
    print(f"  C_IB @ imu.accel + g = {quat_to_dcm(state.q_IB) @ imu.accel + np.array([-9.81, 0.0, 0.0])}")
    print(f"  a_I truth = {a_I_truth[idx]}")