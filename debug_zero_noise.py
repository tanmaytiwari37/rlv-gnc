"""
Zero-noise test: set all IMU/GNSS/radar noise and biases to zero,
start the filter exactly at truth with a tiny P0.
The estimate must track truth to about 1e-6.
If errors grow, report which state drifts first.
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15, MEKFConfig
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

# Initialize MEKF exactly at truth with tiny P0
mekf = create_mekf15(filter_config)

# Initial state from truth_log[0] (t=0.002)
r0 = r_I_truth[0].copy()
v0 = v_I_truth[0].copy()
q0 = q_truth[0].copy()

# Tiny P0
P0 = np.diag([1e-12]*3 + [1e-12]*3 + [1e-12]*3 + [1e-12]*3 + [1e-12]*3)

state = mekf.initialize(r0, v0, q0, P0=P0, b_a=np.zeros(3), b_g=np.zeros(3))

print(f"\nInitial state: r={state.r_I}, v={state.v_I}, q={state.q_IB}")
print(f"Initial truth: r={r0}, v={v0}, q={q0}")

# Organize measurements by time
gnss_dict = {m.t: m for m in gnss_meas}
radar_dict = {m.t: m for m in radar_meas}

# Track errors
max_pos_err = 0.0
max_vel_err = 0.0
max_att_err = 0.0
first_diverge_idx = None

for i, imu in enumerate(imu_meas):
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

# Also check the specific force definition
print("\n--- Checking specific force definition ---")
# IMU measures: f_B = C_BI * (a_I - g_I) + bias_a + noise_a
# For zero bias/noise: f_B = C_BI * (a_I - g_I)
# But the sensor code does: specific_force_B = true_accel_B - gravity_B
# where true_accel_B = C_BI @ a_I and gravity_B = C_BI @ gravity_I
# So specific_force_B = C_BI @ a_I - C_BI @ gravity_I = C_BI @ (a_I - gravity_I)
# This matches: f_B = C_BI * (a_I - g_I)  (since g_I = gravity_I = [-9.81, 0, 0])
# But wait: the true acceleration a_I from the plant is the TOTAL acceleration including gravity?
# Let's check the rigid_body_ode...

# The a_I from truth_log is xdot[IDX_VEL] which is the total inertial acceleration (including gravity)
# The ODE computes vdot = C_IB @ (thrust/m) + g_I + wind effects
# So a_I = total acceleration = thrust/m + gravity + drag
# Then specific force f_B = C_BI * (a_I - g_I) = C_BI * (thrust/m + drag)
# This is correct: IMU measures specific force (non-gravitational acceleration)
# But wait - does the plant's a_I include gravity?
# In landing_sim.py line 247: a_I = xdot[IDX_VEL].copy()
# And xdot = rigid_body_ode which computes vdot = C_IB @ (thrust/m) + g_I + drag
# So a_I = C_IB @ (thrust/m) + g_I + drag
# Then specific force = C_BI @ a_I - gravity_B = C_BI @ (C_IB @ thrust/m + g_I + drag) - C_BI @ g_I
# = thrust/m + C_BI @ drag - C_BI @ g_I + C_BI @ g_I
# = thrust/m + C_BI @ drag
# This is correct for specific force!

# But wait, the filter assumes a_hat = a_meas - b_a, and propagates:
# v_hat_dot = C(q_hat) @ a_hat + g_I
# If a_meas = f_B = C_BI @ (a_I - g_I) = C_BI @ a_I - C_BI @ g_I = C_BI @ a_I + [0, 0, 9.81] (since g_I = [-9.81, 0, 0])
# Then a_hat = a_meas (since b_a=0)
# v_hat_dot = C(q_hat) @ a_hat + g_I = C(q_hat) @ (C_BI @ a_I + [0,0,9.81]) + [-9.81, 0, 0]
# If q_hat is perfect: C(q_hat) = C_IB, so v_hat_dot = C_IB @ (C_BI @ a_I + [0,0,9.81]) + g_I
# = a_I + C_IB @ [0,0,9.81] + [-9.81, 0, 0]
# = a_I + [9.81, 0, 0] + [-9.81, 0, 0] = a_I
# This is correct!

# But what about the gyro? w_meas = omega_B + bias + noise
# w_hat = w_meas (since b_g=0)
# q_hat_dot = 0.5 * q_hat ⊗ [0, w_hat]
# If w_hat = omega_B (perfect), this is correct.

# So the model should be consistent. Let's check if there's a timing issue.
# The filter uses dt=0.002 for predict. The IMU measurements are at 500 Hz.
# But the truth_log starts at t=0.002 (after first plant step), not t=0.
# The filter is initialized at truth_log[0] (t=0.002).
# Then it processes imu_meas[0] which is at t=0.002.
# But the predict step advances the state by dt=0.002 to t=0.004.
# So the filter state at step i corresponds to truth_log at step i+1.
# This is the "off-by-one" issue!

print(f"\nTiming check:")
print(f"  truth_log t[0] = {t_truth[0]:.6f}")
print(f"  imu_meas[0].t = {imu_meas[0].t:.6f}")
print(f"  Filter initialized at truth_log[0] (t={t_truth[0]:.6f})")
print(f"  Then processes imu_meas[0] at t={imu_meas[0].t:.6f} with dt=0.002")
print(f"  Filter state after predict -> t={t_truth[0]+0.002:.6f}")
print(f"  Next truth_log index = 1, t={t_truth[1]:.6f}")