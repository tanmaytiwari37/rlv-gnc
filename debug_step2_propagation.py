"""
Step 2: Propagation-only test
- No GNSS/radar updates
- All noise off (Q=0)
- Initial error drawn from P0
- Run 10 seconds
- Compare actual error at 10s with Phi_total @ e0
- Report relative difference per block and NEES at 10s averaged over 20 seeds
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15, MEKF15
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

# Zero-noise sensor config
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

# Filter config with zero process noise (for propagation test)
filter_config = SensorConfig(
    imu_rate=500.0,
    accel_noise=0.0,
    gyro_noise=0.0,
    accel_bias_rw=0.0,
    gyro_bias_rw=0.0,
    gnss_rate=cfg.sensors.gnss_rate,
    gnss_pos_noise=cfg.sensors.gnss_pos_noise,
    gnss_vel_noise=cfg.sensors.gnss_vel_noise,
    radar_rate=cfg.sensors.radar_rate,
    radar_noise=cfg.sensors.radar_noise,
)

# Generate zero-noise sensor data (for reference trajectory)
suite = SensorSuite(sensor_config_zero, seed=0)

imu_meas = []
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

# Find IMU measurements in the first 10 seconds (5000 steps at 500Hz)
dt = 0.002
n_steps_10s = int(10.0 / dt)  # 5000 steps
imu_10s = imu_meas[:n_steps_10s]
print(f"Using {len(imu_10s)} IMU measurements for 10s propagation")

# Build true bias lookup
true_ba_dict = {}
true_bg_dict = {}
for t, ba, bg in true_bias_history:
    true_ba_dict[round(t, 6)] = ba
    true_bg_dict[round(t, 6)] = bg

# Run 20 seeds
n_seeds = 20
n_states = 15

# State blocks for reporting
block_names = ['pos', 'vel', 'att', 'ba', 'bg']
block_slices = [slice(0,3), slice(3,6), slice(6,9), slice(9,12), slice(12,15)]

# Track errors
all_actual_errors = np.zeros((n_seeds, n_states))
all_nees_at_10s = np.zeros(n_seeds)
all_nees_blocks = np.zeros((n_seeds, 5))
all_rel_diffs = np.zeros((n_seeds, 5))

for seed in range(n_seeds):
    rng = np.random.default_rng(seed + 1000)

    # P0 from config
    P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)

    # Sample initial error from P0
    dx0 = rng.multivariate_normal(np.zeros(15), P0)

    # Initial true state at t=0.002 (first truth log)
    r_t = r_I_truth[0]
    v_t = v_I_truth[0]
    q_t = q_truth[0]
    _, ba_t, bg_t = true_bias_history[0]

    # Perturb initial state by -dx0 (so error = dx0)
    dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
    dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
    q0 = quat_normalize(quat_mul(q_t, dq_conj))

    # Initialize filter
    mekf = create_mekf15(filter_config)
    state = mekf.initialize(
        r_t - dx0[0:3],
        v_t - dx0[3:6],
        q0,
        P0=P0.copy(),
        b_a=ba_t - dx0[9:12],
        b_g=bg_t - dx0[12:15]
    )

    # Also track the full Phi matrix
    Phi_total = np.eye(15)

    # Propagate for 10 seconds (5000 steps) - NO UPDATES
    for i, imu in enumerate(imu_10s):
        t = imu.t

        # Build F and G at start of step for Phi
        a_hat = imu.accel - state.b_a
        w_hat = imu.gyro - state.b_g
        C_hat = quat_to_dcm(state.q_IB)

        F = mekf._build_F(C_hat, a_hat, w_hat)
        G = mekf._build_G(C_hat)

        # Phi for this step
        Fdt = F * dt
        Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)

        # Accumulate Phi_total
        Phi_total = Phi_step @ Phi_total

        # Predict (no updates)
        state = mekf.predict(state, imu.accel, imu.gyro, dt)

    # At t=10s (after 5000 steps), compare actual error with Phi_total @ dx0
    # Find truth index at t=10.0
    idx = np.argmin(np.abs(t_truth - 10.0))

    # Actual error
    dr = r_I_truth[idx] - state.r_I
    dv = v_I_truth[idx] - state.v_I

    qe = state.q_IB
    qe_conj = np.array([qe[0], -qe[1], -qe[2], -qe[3]])
    dqe = quat_mul(qe_conj, q_truth[idx])
    if dqe[0] < 0:
        dqe = -dqe
    dtheta = 2.0 * dqe[1:]

    t_key = round(10.0, 6)
    true_ba = true_ba_dict.get(t_key, np.zeros(3))
    true_bg = true_bg_dict.get(t_key, np.zeros(3))
    dba = true_ba - state.b_a
    dbg = true_bg - state.b_g

    actual_error = np.concatenate([dr, dv, dtheta, dba, dbg])
    all_actual_errors[seed] = actual_error

    # Predicted error from Phi
    predicted_error = Phi_total @ dx0

    # Relative difference per block
    for b_idx, sl in enumerate(block_slices):
        actual_block = actual_error[sl]
        predicted_block = predicted_error[sl]

        norm_actual = np.linalg.norm(actual_block)
        norm_predicted = np.linalg.norm(predicted_block)
        norm_diff = np.linalg.norm(actual_block - predicted_block)

        if norm_predicted > 1e-12:
            rel_diff = norm_diff / norm_predicted
        else:
            rel_diff = norm_diff

        all_rel_diffs[seed, b_idx] = rel_diff

    # NEES at 10s
    P_10s = state.P
    try:
        nees_full = actual_error @ np.linalg.inv(P_10s) @ actual_error
        all_nees_at_10s[seed] = nees_full

        for b_idx, sl in enumerate(block_slices):
            block_P = P_10s[sl, sl]
            block_error = actual_error[sl]
            nees_block = block_error @ np.linalg.inv(block_P) @ block_error
            all_nees_blocks[seed, b_idx] = nees_block
    except np.linalg.LinAlgError:
        pass

# Report results
print("\n" + "="*70)
print("STEP 2: PROPAGATION-ONLY TEST (10s, zero noise, no updates)")
print("="*70)

print(f"\nSeeds: {n_seeds}")
print(f"Steps: {len(imu_10s)} (dt={dt}s)")

print("\n--- Relative difference: ||actual - Phi*dx0|| / ||Phi*dx0|| ---")
for b_idx, name in enumerate(block_names):
    rel_diffs = all_rel_diffs[:, b_idx]
    print(f"  {name:4s}: mean={np.mean(rel_diffs):.4e}, max={np.max(rel_diffs):.4e}, min={np.min(rel_diffs):.4e}")

print("\n--- NEES at 10s (full 15-state) ---")
print(f"  Mean: {np.mean(all_nees_at_10s):.2f}")
print(f"  Expected (15): 15.0")
print(f"  Per seed: {all_nees_at_10s}")

print("\n--- NEES at 10s per block ---")
for b_idx, name in enumerate(block_names):
    nees = all_nees_blocks[:, b_idx]
    expected = 3.0  # 3 DOF per block
    print(f"  {name:4s}: mean={np.mean(nees):.2f}, expected={expected}, ratio={np.mean(nees)/expected:.2f}x")

# Check if Phi matches the actual propagation
print("\n--- Phi vs Actual Propagation Check ---")
mean_rel_diff = np.mean(all_rel_diffs, axis=0)
max_rel_diff = np.max(all_rel_diffs, axis=0)

for b_idx, name in enumerate(block_names):
    print(f"  {name:4s}: mean_rel_diff={mean_rel_diff[b_idx]:.4e}, max_rel_diff={max_rel_diff[b_idx]:.4e}")

# Check if covariance propagation matches Phi P0 Phi^T
# For zero noise, P at 10s should be Phi_total P0 Phi_total^T
print("\n--- Covariance Propagation Check ---")
# Use first seed's Phi_total and P
# Re-run to get final P and Phi
rng = np.random.default_rng(1000)
dx0 = rng.multivariate_normal(np.zeros(15), P0)
r_t = r_I_truth[0]; v_t = v_I_truth[0]; q_t = q_truth[0]
_, ba_t, bg_t = true_bias_history[0]
dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
q0 = quat_normalize(quat_mul(q_t, dq_conj))

mekf = create_mekf15(filter_config)
state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0.copy(), b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])

Phi_total = np.eye(15)
for i, imu in enumerate(imu_10s):
    a_hat = imu.accel - state.b_a
    w_hat = imu.gyro - state.b_g
    C_hat = quat_to_dcm(state.q_IB)
    F = mekf._build_F(C_hat, a_hat, w_hat)
    Fdt = F * dt
    Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
    Phi_total = Phi_step @ Phi_total
    state = mekf.predict(state, imu.accel, imu.gyro, dt)

P_predicted = Phi_total @ P0 @ Phi_total.T
P_actual = state.P

# Relative difference in covariance
cov_diff = np.abs(P_actual - P_predicted) / (np.abs(P_predicted) + 1e-12)
print(f"  Max relative diff in P: {np.max(cov_diff):.4e}")
print(f"  Mean relative diff in P: {np.mean(cov_diff):.4e}")

# Check diagonal blocks
for b_idx, name in enumerate(block_names):
    sl = block_slices[b_idx]
    diff = np.abs(P_actual[sl, sl] - P_predicted[sl, sl]) / (np.abs(P_predicted[sl, sl]) + 1e-12)
    print(f"  {name:4s} block: max_rel_diff={np.max(diff):.4e}, mean_rel_diff={np.mean(diff):.4e}")

print("\n--- Summary ---")
if np.all(mean_rel_diff < 1e-6):
    print("PASS: Phi propagation matches actual error propagation (within 1e-6)")
else:
    print("FAIL: Significant mismatch between Phi and actual propagation")
    print("  This indicates F matrix or Phi computation is incorrect")

if np.max(cov_diff) < 1e-6:
    print("PASS: Covariance propagation matches Phi*P0*Phi^T")
else:
    print("FAIL: Covariance propagation mismatch")