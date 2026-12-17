"""
Step 4: NEES averaged over 20+ seeds for full configuration
- Full IMU + GNSS + Radar
- 30 seeds
- Report NEES per block and overall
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

# Remove duplicate
t_truth = truth_log['t']
r_I_truth = truth_log['r_I']
v_I_truth = truth_log['v_I']
q_truth = truth_log['q']
omega_B_truth = truth_log['omega_B']
a_I_truth = truth_log['a_I']

unique_indices = np.where(np.concatenate(([True], np.diff(t_truth) > 1e-12)))[0]
t_truth = t_truth[unique_indices]
r_I_truth = r_I_truth[unique_indices]
v_I_truth = v_I_truth[unique_indices]
q_truth = q_truth[unique_indices]
omega_B_truth = omega_B_truth[unique_indices]
a_I_truth = a_I_truth[unique_indices]

# Sensor config with noise
sensor_config = cfg.sensors
filter_config = cfg.sensors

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

print(f"IMU: {len(imu_meas)}, GNSS: {len(gnss_meas)}, Radar: {len(radar_meas)}")

# Build true bias lookup
true_ba_dict = {}
true_bg_dict = {}
for t, ba, bg in true_bias_history:
    true_ba_dict[round(t, 6)] = ba
    true_bg_dict[round(t, 6)] = bg

# Initial state at t=0.002
r_t = r_I_truth[0]
v_t = v_I_truth[0]
q_t = q_truth[0]
_, ba_t, bg_t = true_bias_history[0]

dt = 0.002
n_steps = len(imu_meas)

# Run 30 seeds
n_seeds = 30
block_names = ['pos', 'vel', 'att', 'ba', 'bg']
block_slices = [slice(0,3), slice(3,6), slice(6,9), slice(9,12), slice(12,15)]

all_nees = np.zeros((n_seeds, len(block_names) + 1))  # +1 for full 15-state

print(f"\nRunning {n_seeds} seeds...")

for seed in range(n_seeds):
    rng = np.random.default_rng(seed + 5000)
    P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
    dx0 = rng.multivariate_normal(np.zeros(15), P0)

    dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
    dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
    q0 = quat_normalize(quat_mul(q_t, dq_conj))

    mekf = create_mekf15(filter_config)
    state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0.copy(),
                            b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])

    gnss_dict = {m.t: m for m in gnss_meas}
    radar_dict = {m.t: m for m in radar_meas}

    for imu in imu_meas:
        t = imu.t
        state = mekf.predict(state, imu.accel, imu.gyro, dt)

        gnss = gnss_dict.get(t)
        if gnss:
            state = mekf.update_gnss_pos(state, gnss.pos)
            state = mekf.update_gnss_vel(state, gnss.vel)

        radar = radar_dict.get(t)
        if radar:
            state = mekf.update_radar(state, radar.altitude)

    # Compute final NEES
    idx = np.argmin(np.abs(t_truth - t_truth[-1]))
    dr = r_I_truth[idx] - state.r_I
    dv = v_I_truth[idx] - state.v_I

    qe = state.q_IB
    qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
    dqe = quat_mul(qe_conj, q_truth[idx])
    if dqe[0] < 0: dqe = -dqe
    dtheta = 2.0 * dqe[1:]

    t_key = round(t_truth[-1], 6)
    true_ba = true_ba_dict.get(t_key, np.zeros(3))
    true_bg = true_bg_dict.get(t_key, np.zeros(3))
    dba = true_ba - state.b_a
    dbg = true_bg - state.b_g

    error = np.concatenate([dr, dv, dtheta, dba, dbg])
    P = state.P

    try:
        # Full NEES
        nees_full = error @ np.linalg.inv(P) @ error
        all_nees[seed, 0] = nees_full

        # Per block
        for b_idx, sl in enumerate(block_slices):
            block_P = P[sl, sl]
            block_error = error[sl]
            nees_block = block_error @ np.linalg.inv(block_P) @ block_error
            all_nees[seed, b_idx + 1] = nees_block
    except np.linalg.LinAlgError:
        pass

print("\n" + "="*70)
print("STEP 4: FULL CONFIGURATION NEES (30 seeds)")
print("="*70)

print(f"\nFull 15-state NEES: mean={np.mean(all_nees[:, 0]):.2f}, expected=15.0, ratio={np.mean(all_nees[:, 0])/15.0:.2f}x")
print(f"  Per seed: {all_nees[:, 0]}")

for b_idx, name in enumerate(block_names):
    nees = all_nees[:, b_idx + 1]
    expected = 3.0
    print(f"  {name:4s}: mean={np.mean(nees):.2f}, expected={expected}, ratio={np.mean(nees)/expected:.2f}x, std={np.std(nees):.2f}")

# Also compute time-averaged NEES
print("\n--- Time-averaged NEES (every 5 seconds) ---")
# Run one seed with time tracking
seed = 5000
rng = np.random.default_rng(seed)
P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
dx0 = rng.multivariate_normal(np.zeros(15), P0)

dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
q0 = quat_normalize(quat_mul(q_t, dq_conj))

mekf = create_mekf15(filter_config)
state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0.copy(),
                        b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])

gnss_dict = {m.t: m for m in gnss_meas}
radar_dict = {m.t: m for m in radar_meas}

time_points = []
nees_time = {name: [] for name in block_names + ['full']}

for imu in imu_meas:
    t = imu.t
    state = mekf.predict(state, imu.accel, imu.gyro, dt)

    gnss = gnss_dict.get(t)
    if gnss:
        state = mekf.update_gnss_pos(state, gnss.pos)
        state = mekf.update_gnss_vel(state, gnss.vel)

    radar = radar_dict.get(t)
    if radar:
        state = mekf.update_radar(state, radar.altitude)

    if t >= 5.0 and t % 5.0 < 0.002:
        idx = np.argmin(np.abs(t_truth - t))
        dr = r_I_truth[idx] - state.r_I
        dv = v_I_truth[idx] - state.v_I

        qe = state.q_IB
        qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
        dqe = quat_mul(qe_conj, q_truth[idx])
        if dqe[0] < 0: dqe = -dqe
        dtheta = 2.0 * dqe[1:]

        t_key = round(t, 6)
        true_ba = true_ba_dict.get(t_key, np.zeros(3))
        true_bg = true_bg_dict.get(t_key, np.zeros(3))
        dba = true_ba - state.b_a
        dbg = true_bg - state.b_g

        error = np.concatenate([dr, dv, dtheta, dba, dbg])
        P = state.P

        try:
            nees_full = error @ np.linalg.inv(P) @ error
            nees_time['full'].append(nees_full)

            for b_idx, sl in enumerate(block_slices):
                block_P = P[sl, sl]
                block_error = error[sl]
                nees_block = block_error @ np.linalg.inv(block_P) @ block_error
                nees_time[block_names[b_idx]].append(nees_block)

            time_points.append(t)
        except np.linalg.LinAlgError:
            pass

print(f"\n{'Time':>6} {'Full':>6} {'Pos':>6} {'Vel':>6} {'Att':>6} {'BA':>6} {'BG':>6}")
for i, t in enumerate(time_points):
    print(f"{t:6.1f} {nees_time['full'][i]:6.2f} {nees_time['pos'][i]:6.2f} {nees_time['vel'][i]:6.2f} {nees_time['att'][i]:6.2f} {nees_time['ba'][i]:6.2f} {nees_time['bg'][i]:6.2f}")

print(f"\nAverage over time:")
for name in block_names + ['full']:
    vals = nees_time[name]
    expected = 15.0 if name == 'full' else 3.0
    print(f"  {name:4s}: mean={np.mean(vals):.2f}, expected={expected}, ratio={np.mean(vals)/expected:.2f}x")

print("\n--- Summary ---")
full_mean = np.mean(all_nees[:, 0])
if 12 < full_mean < 18:
    print("PASS: Full NEES within expected range (12-18)")
else:
    print(f"FAIL: Full NEES = {full_mean:.2f}, expected ~15")

# Check per block
all_pass = True
for b_idx, name in enumerate(block_names):
    nees = all_nees[:, b_idx + 1]
    if 2.0 < np.mean(nees) < 4.0:
        print(f"PASS: {name} NEES = {np.mean(nees):.2f} within range")
    else:
        print(f"FAIL: {name} NEES = {np.mean(nees):.2f}, expected ~3")
        all_pass = False

if all_pass and 12 < full_mean < 18:
    print("\nOVERALL: PASS - Filter is consistent")
else:
    print("\nOVERALL: FAIL - Filter has consistency issues")