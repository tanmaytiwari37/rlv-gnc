"""
Step 2b: Propagation-only test with SMALL initial errors
- Test if nonlinearity is causing the Phi vs actual mismatch
- Use 1% of P0 for initial errors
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

# Filter config with zero process noise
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

# Generate zero-noise sensor data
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

dt = 0.002
n_steps_10s = int(10.0 / dt)
imu_10s = imu_meas[:n_steps_10s]

true_ba_dict = {}
true_bg_dict = {}
for t, ba, bg in true_bias_history:
    true_ba_dict[round(t, 6)] = ba
    true_bg_dict[round(t, 6)] = bg

# Test with different error scales
scales = [1.0, 0.1, 0.01, 0.001, 0.0001]

for scale in scales:
    print(f"\n{'='*60}")
    print(f"Scale: {scale} (P0 * {scale**2})")
    print(f"{'='*60}")

    n_seeds = 20
    all_rel_diffs = np.zeros((n_seeds, 5))
    all_nees_blocks = np.zeros((n_seeds, 5))

    block_names = ['pos', 'vel', 'att', 'ba', 'bg']
    block_slices = [slice(0,3), slice(3,6), slice(6,9), slice(9,12), slice(12,15)]

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed + 1000)

        # P0 from config
        P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
        P0_scaled = P0 * (scale**2)

        # Sample initial error from SCALED P0
        dx0 = rng.multivariate_normal(np.zeros(15), P0_scaled)

        # Initial true state at t=0.002
        r_t = r_I_truth[0]
        v_t = v_I_truth[0]
        q_t = q_truth[0]
        _, ba_t, bg_t = true_bias_history[0]

        # Perturb initial state by -dx0
        dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
        dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
        q0 = quat_normalize(quat_mul(q_t, dq_conj))

        # Initialize filter with SCALED P0
        mekf = create_mekf15(filter_config)
        state = mekf.initialize(
            r_t - dx0[0:3],
            v_t - dx0[3:6],
            q0,
            P0=P0_scaled.copy(),
            b_a=ba_t - dx0[9:12],
            b_g=bg_t - dx0[12:15]
        )

        # Track Phi
        Phi_total = np.eye(15)

        # Propagate 10s - NO UPDATES
        for i, imu in enumerate(imu_10s):
            a_hat = imu.accel - state.b_a
            w_hat = imu.gyro - state.b_g
            C_hat = quat_to_dcm(state.q_IB)

            F = mekf._build_F(C_hat, a_hat, w_hat)
            Fdt = F * dt
            Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
            Phi_total = Phi_step @ Phi_total

            state = mekf.predict(state, imu.accel, imu.gyro, dt)

        # Compare at t=10s
        idx = np.argmin(np.abs(t_truth - 10.0))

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
        predicted_error = Phi_total @ dx0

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

        # NEES
        P_10s = state.P
        try:
            for b_idx, sl in enumerate(block_slices):
                block_P = P_10s[sl, sl]
                block_error = actual_error[sl]
                nees_block = block_error @ np.linalg.inv(block_P) @ block_error
                all_nees_blocks[seed, b_idx] = nees_block
        except np.linalg.LinAlgError:
            pass

    print(f"Relative difference: ||actual - Phi*dx0|| / ||Phi*dx0||")
    for b_idx, name in enumerate(block_names):
        rel_diffs = all_rel_diffs[:, b_idx]
        print(f"  {name:4s}: mean={np.mean(rel_diffs):.4e}, max={np.max(rel_diffs):.4e}")

    print(f"\nNEES per block (expected=3.0):")
    for b_idx, name in enumerate(block_names):
        nees = all_nees_blocks[:, b_idx]
        print(f"  {name:4s}: mean={np.mean(nees):.2f}, ratio={np.mean(nees)/3.0:.2f}x")

print("\n\n=== CONCLUSION ===")
print("If relative difference -> 0 as scale -> 0, it's nonlinearity.")
print("If NEES -> 3.0 as scale -> 0, the filter is consistent for small errors.")