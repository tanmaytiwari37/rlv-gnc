"""
Step 1c: Zero-noise test with proper timing
- All IMU/GNSS/radar noise = 0
- All biases = 0
- Initial error = 0 (start exactly at truth)
- Tiny P0
- Filter must track truth to ~1e-6
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize, quat_conj

cfg = load_config()

# Sensor config with zero noise/bias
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
print("Running simulation...")
result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
truth_log = result.truth_log

# Remove duplicate from truth log
t_truth = truth_log['t']
r_I_truth = truth_log['r_I']
v_I_truth = truth_log['v_I']
q_truth = truth_log['q']
omega_B_truth = truth_log['omega_B']
a_I_truth = truth_log['a_I']
mass_truth = truth_log['mass']

# Remove duplicate (keep first)
unique_indices = np.where(np.concatenate(([True], np.diff(t_truth) > 1e-12)))[0]
t_truth = t_truth[unique_indices]
r_I_truth = r_I_truth[unique_indices]
v_I_truth = v_I_truth[unique_indices]
q_truth = q_truth[unique_indices]
omega_B_truth = omega_B_truth[unique_indices]
a_I_truth = a_I_truth[unique_indices]
mass_truth = mass_truth[unique_indices]

print(f"Truth log after dedup: {len(t_truth)} samples")
print(f"  t[0] = {t_truth[0]:.6f}")
print(f"  t[-1] = {t_truth[-1]:.6f}")
print(f"  dt uniform: {np.allclose(np.diff(t_truth), 0.002)}")

# Generate zero-noise sensor data
suite = SensorSuite(sensor_config_zero, seed=0)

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
print(f"IMU times: {np.array([m.t for m in imu_meas])[:5]}...")

# Verify IMU times match truth times
imu_times = np.array([m.t for m in imu_meas])
print(f"IMU times match truth: {np.allclose(imu_times, t_truth)}")

# ============================================================
# PROPER TIMING:
# Initialize filter at t=0 with initial conditions
# Loop over ALL imu_meas (starting at t=0.002)
# Each predict advances state from current t to IMU time t
# After predict, filter state is at IMU time t
# Compare to truth at same time t
# ============================================================

# Get initial conditions from config
# The simulation uses reference trajectory initial attitude
# Let's use the first truth state as "truth at t=0.002" and work backwards
# Actually, the initial state at t=0 is:
# r0 = [1000.0, 0.0, 300.0]
# v0 = [-50.0, 0.0, -10.0]
# q0 = level (from reference trajectory at t=0)

# We can approximate q0 as identity since the initial tilt is tiny
# But better: use the first truth state's q (which is very close to identity)
# and the fact that the first plant step is tiny

# For zero-noise test, let's initialize at the FIRST truth time (t=0.002)
# with the truth state, then process NO IMU measurements before that
# Actually, the proper way:
# Initialize at t=0 with config initial conditions
# Then process imu_meas[0] at t=0.002 to advance to t=0.002
# Then state matches truth_log[0]

# But we don't have truth at t=0. Let's use the config initial conditions
# and the reference trajectory initial attitude

# The reference trajectory initial attitude comes from LCvX solution
# At t=0, the reference has some pitch/yaw
# Let's get it from the first truth state by integrating backwards
# Or just use the first truth state's q since the change in 0.002s is tiny

r0 = np.array([cfg.sim.init_altitude, 0.0, cfg.sim.init_downrange])
v0 = np.array(cfg.sim.init_velocity)
# Use first truth q as proxy for t=0 q (difference is ~1e-5 rad)
q0 = q_truth[0].copy()

print(f"\nFilter initial conditions:")
print(f"  r0 = {r0}")
print(f"  v0 = {v0}")
print(f"  q0 = {q0}")

# Tiny P0
P0 = np.diag([1e-12]*3 + [1e-12]*3 + [1e-12]*3 + [1e-12]*3 + [1e-12]*3)

mekf = create_mekf15(filter_config)
state = mekf.initialize(r0, v0, q0, P0=P0, b_a=np.zeros(3), b_g=np.zeros(3))

print(f"\nInitialized filter at t=0:")
print(f"  r = {state.r_I}")
print(f"  v = {state.v_I}")
print(f"  q = {state.q_IB}")

# Organize measurements
gnss_dict = {m.t: m for m in gnss_meas}
radar_dict = {m.t: m for m in radar_meas}

# Track errors
max_pos_err = 0.0
max_vel_err = 0.0
max_att_err = 0.0
max_ba_err = 0.0
max_bg_err = 0.0
first_diverge = None

# Loop over ALL IMU measurements (starting at t=0.002)
for i, imu in enumerate(imu_meas):
    t = imu.t

    # Predict from current state time to IMU time t
    # The filter state time advances with each predict
    # We need to track the filter's current time
    # First predict: from t=0 to t=0.002 (dt=0.002)
    # Subsequent: from previous t to current t (dt=0.002)

    state = mekf.predict(state, imu.accel, imu.gyro, 0.002)

    # Update if measurements available
    gnss = gnss_dict.get(t)
    radar = radar_dict.get(t)

    if gnss:
        state = mekf.update_gnss_pos(state, gnss.pos)
        state = mekf.update_gnss_vel(state, gnss.vel)
    if radar:
        state = mekf.update_radar(state, radar.altitude)

    # Find corresponding truth index (truth_log starts at t=0.002)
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

    if first_diverge is None and (pos_err > 1e-6 or vel_err > 1e-6 or att_err > 1e-6):
        first_diverge = (i, t, pos_err, vel_err, np.degrees(att_err), dr, dv, dtheta)

print(f"\nMaximum errors over full trajectory:")
print(f"  max_pos_err = {max_pos_err:.2e}")
print(f"  max_vel_err = {max_vel_err:.2e}")
print(f"  max_att_err = {np.degrees(max_att_err):.2e} deg")

if first_diverge:
    i, t, pe, ve, ae, dr, dv, dtheta = first_diverge
    print(f"\nFirst divergence at step {i}, t={t:.3f}:")
    print(f"  pos_err = {pe:.2e}")
    print(f"  vel_err = {ve:.2e}")
    print(f"  att_err = {ae:.2e} deg")
    print(f"  dr = {dr}")
    print(f"  dv = {dv}")
    print(f"  dtheta = {dtheta}")
else:
    print("\nPASS: Filter tracks truth to ~1e-6")

# Also print first few steps detail
print("\n--- First 5 steps detail ---")
mekf2 = create_mekf15(filter_config)
state2 = mekf2.initialize(r0, v0, q0, P0=P0, b_a=np.zeros(3), b_g=np.zeros(3))

for i, imu in enumerate(imu_meas[:5]):
    t = imu.t
    print(f"\nStep {i}: t={t:.6f}")
    print(f"  imu.accel = {imu.accel}")
    print(f"  imu.gyro = {imu.gyro}")

    idx = np.argmin(np.abs(t_truth - t))
    print(f"  Truth before predict: r={r_I_truth[idx]}, v={v_I_truth[idx]}")
    print(f"  Filter before predict: r={state2.r_I}, v={state2.v_I}")

    state2 = mekf2.predict(state2, imu.accel, imu.gyro, 0.002)

    idx = np.argmin(np.abs(t_truth - t))
    print(f"  Truth after predict:  r={r_I_truth[idx]}, v={v_I_truth[idx]}")
    print(f"  Filter after predict: r={state2.r_I}, v={state2.v_I}")

    dr = r_I_truth[idx] - state2.r_I
    dv = v_I_truth[idx] - state2.v_I
    print(f"  dr = {dr} (norm={np.linalg.norm(dr):.2e})")
    print(f"  dv = {dv} (norm={np.linalg.norm(dv):.2e})")