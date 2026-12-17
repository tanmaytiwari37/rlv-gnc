"""
Step 3: One measurement type at a time
- IMU + GNSS only vs IMU + radar only
- 20 seeds each
- Check radar H against finite differences
- Report NEES per block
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

# Sensor config with noise (for realistic measurements)
sensor_config = cfg.sensors

# Filter config (nominal noise)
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

# Run test with GNSS only
def run_filter(use_gnss, use_radar, seed_offset=0, n_seeds=20):
    block_names = ['pos', 'vel', 'att', 'ba', 'bg']
    block_slices = [slice(0,3), slice(3,6), slice(6,9), slice(9,12), slice(12,15)]

    all_nees = np.zeros((n_seeds, len(block_names)))

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed + seed_offset)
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

            if use_gnss:
                gnss = gnss_dict.get(t)
                if gnss:
                    state = mekf.update_gnss_pos(state, gnss.pos)
                    state = mekf.update_gnss_vel(state, gnss.vel)

            if use_radar:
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
            for b_idx, sl in enumerate(block_slices):
                block_P = P[sl, sl]
                block_error = error[sl]
                nees_block = block_error @ np.linalg.inv(block_P) @ block_error
                all_nees[seed, b_idx] = nees_block
        except np.linalg.LinAlgError:
            pass

    return all_nees

print("\n" + "="*70)
print("STEP 3: ONE MEASUREMENT TYPE AT A TIME")
print("="*70)

# Test 1: IMU + GNSS only
print("\n--- Test 1: IMU + GNSS only ---")
nees_gnss = run_filter(use_gnss=True, use_radar=False, seed_offset=2000)
for b_idx, name in enumerate(['pos', 'vel', 'att', 'ba', 'bg']):
    nees = nees_gnss[:, b_idx]
    print(f"  {name:4s}: mean={np.mean(nees):.2f}, expected=3.0, ratio={np.mean(nees)/3.0:.2f}x")

# Test 2: IMU + Radar only
print("\n--- Test 2: IMU + Radar only ---")
nees_radar = run_filter(use_gnss=False, use_radar=True, seed_offset=3000)
for b_idx, name in enumerate(['pos', 'vel', 'att', 'ba', 'bg']):
    nees = nees_radar[:, b_idx]
    print(f"  {name:4s}: mean={np.mean(nees):.2f}, expected=3.0, ratio={np.mean(nees)/3.0:.2f}x")

# Test 3: IMU + GNSS + Radar (full)
print("\n--- Test 3: IMU + GNSS + Radar (full) ---")
nees_full = run_filter(use_gnss=True, use_radar=True, seed_offset=4000)
for b_idx, name in enumerate(['pos', 'vel', 'att', 'ba', 'bg']):
    nees = nees_full[:, b_idx]
    print(f"  {name:4s}: mean={np.mean(nees):.2f}, expected=3.0, ratio={np.mean(nees)/3.0:.2f}x")

# Test radar H against finite differences
print("\n--- Radar H matrix check (finite differences) ---")
mekf = create_mekf15(filter_config)
state = mekf.initialize(r_t, v_t, q_t, P0=np.eye(15)*1e-3, b_a=ba_t, b_g=bg_t)

# Pick a radar measurement time
radar_sample = radar_meas[100]
t_radar = radar_sample.t
rho_meas = radar_sample.altitude

# Build F and propagate to radar time
for imu in imu_meas:
    if imu.t >= t_radar:
        break
    state = mekf.predict(state, imu.accel, imu.gyro, dt)

# Now compute radar H analytically
C_hat = quat_to_dcm(state.q_IB)
h_hat = state.r_I[0]
c_hat = C_hat[0, 0]
e1 = np.array([1.0, 0.0, 0.0])

H_analytical = np.zeros((1, 15))
H_analytical[0, 0:3] = (1.0 / c_hat) * e1
C_e1 = C_hat @ e1
e1_cross = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
H_analytical[0, 6:9] = (h_hat / (c_hat * c_hat)) * (e1 @ C_hat @ e1_cross)

# Finite differences
eps = 1e-7
H_fd = np.zeros((1, 15))
for j in range(15):
    dx = np.zeros(15)
    dx[j] = eps

    # Perturb state
    state_pert = state.copy()
    state_pert.r_I += dx[0:3]
    state_pert.v_I += dx[3:6]
    if np.linalg.norm(dx[6:9]) > 1e-12:
        dq_pert = np.array([1.0, *(0.5 * dx[6:9])])
        dq_pert = quat_normalize(dq_pert)
        state_pert.q_IB = quat_normalize(quat_mul(state_pert.q_IB, dq_pert))
    state_pert.b_a += dx[9:12]
    state_pert.b_g += dx[12:15]

    # Compute rho for perturbed state
    C_pert = quat_to_dcm(state_pert.q_IB)
    h_pert = state_pert.r_I[0]
    c_pert = C_pert[0, 0]
    rho_pert = h_pert / c_pert if abs(c_pert) > 1e-6 else 0.0

    # Nominal rho
    rho_nom = h_hat / c_hat

    H_fd[0, j] = (rho_pert - rho_nom) / eps

print(f"Analytical H: {H_analytical.flatten()}")
print(f"Finite diff H: {H_fd.flatten()}")
print(f"Relative diff: {np.abs(H_analytical - H_fd) / (np.abs(H_fd) + 1e-12)}")