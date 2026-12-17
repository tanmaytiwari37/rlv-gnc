"""
Column-by-column Phi check
- No measurement updates, no noise, 1s propagation
- For each of 15 error states, initialize error ONLY in that state
- Run at two sizes: e0 = 0.1*sigma0 and e0 = 0.01*sigma0
- Report 5x5 table (initial block x resulting block) of relative difference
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

# Zero-noise sensor config for reference trajectory
sensor_config_zero = SensorConfig(
    imu_rate=500.0, accel_noise=0.0, gyro_noise=0.0,
    accel_bias_rw=0.0, gyro_bias_rw=0.0,
    gnss_rate=5.0, gnss_pos_noise=0.0, gnss_vel_noise=0.0,
    radar_rate=20.0, radar_noise=0.0,
)

# Filter config with zero process noise
filter_config = SensorConfig(
    imu_rate=500.0, accel_noise=0.0, gyro_noise=0.0,
    accel_bias_rw=0.0, gyro_bias_rw=0.0,
    gnss_rate=cfg.sensors.gnss_rate, gnss_pos_noise=cfg.sensors.gnss_pos_noise,
    gnss_vel_noise=cfg.sensors.gnss_vel_noise,
    radar_rate=cfg.sensors.radar_rate, radar_noise=cfg.sensors.radar_noise,
)

# Generate zero-noise IMU sequence along nominal trajectory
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

# Use first 1 second (500 steps)
dt = 0.002
n_steps_1s = int(1.0 / dt)
imu_1s = imu_meas[:n_steps_1s]

# True bias lookup
true_ba_dict = {}
true_bg_dict = {}
for t, ba, bg in true_bias_history:
    true_ba_dict[round(t, 6)] = ba
    true_bg_dict[round(t, 6)] = bg

# Initial nominal state at t=0.002
r_t = r_I_truth[0]
v_t = v_I_truth[0]
q_t = q_truth[0]
_, ba_t, bg_t = true_bias_history[0]

# P0 sigmas
P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
sigmas = np.sqrt(np.diag(P0))
print("P0 sigmas:")
print(f"  dr: {sigmas[0:3]}")
print(f"  dv: {sigmas[3:6]}")
print(f"  dtheta: {sigmas[6:9]} (deg: {np.degrees(sigmas[6:9])})")
print(f"  dba: {sigmas[9:12]}")
print(f"  dbg: {sigmas[12:15]}")

# Error state blocks
block_names = ['dr', 'dv', 'dtheta', 'dba', 'dbg']
block_slices = [slice(0,3), slice(3,6), slice(6,9), slice(9,12), slice(12,15)]
state_names = ['dr_x', 'dr_y', 'dr_z', 'dv_x', 'dv_y', 'dv_z',
               'dtheta_x', 'dtheta_y', 'dtheta_z',
               'dba_x', 'dba_y', 'dba_z', 'dbg_x', 'dbg_y', 'dbg_z']

# Convention:
# dr = r - r_hat (true - estimated)
# dv = v - v_hat
# q = q_hat ⊗ dq(dtheta)  [right-multiplied, so dq = q_hat^{-1} ⊗ q = [1, 0.5*dtheta]]
# dtheta = 2 * vec(dq)  (small angle)
# db_a = b_a - b_a_hat
# db_g = b_g - b_g_hat

print("\nConvention:")
print("  dr = r_true - r_est")
print("  dv = v_true - v_est")
print("  q_true = q_est ⊗ [1, 0.5*dtheta]  (right-multiplied)")
print("  dba = b_a_true - b_a_est")
print("  dbg = b_g_true - b_g_est")

sizes = [0.1, 0.01]  # e0 = size * sigma0

for size in sizes:
    print(f"\n{'='*80}")
    print(f"INITIAL ERROR SIZE: {size} * sigma0")
    print(f"{'='*80}")

    # Table: rows = initial error block, cols = resulting error block
    rel_diff_table = np.zeros((5, 5))

    for init_block_idx, init_sl in enumerate(block_slices):
        for init_axis in range(3):
            state_idx = init_sl.start + init_axis

            # Create nominal filter
            mekf_nom = create_mekf15(filter_config)
            state_nom = mekf_nom.initialize(r_t, v_t, q_t, P0=P0.copy(), b_a=ba_t, b_g=bg_t)

            # Create perturbed filter with error ONLY in this state
            dx0 = np.zeros(15)
            dx0[state_idx] = size * sigmas[state_idx]

            mekf_pert = create_mekf15(filter_config)
            # Error convention: true = est + error
            # dr = r_true - r_est = dx0[0:3]  => r_true = r_est + dx0[0:3]
            # dv = v_true - v_est = dx0[3:6]  => v_true = v_est + dx0[3:6]
            # q_true = q_est ⊗ dq(dtheta), dtheta = dx0[6:9]
            # dba = b_a_true - b_a_est = dx0[9:12] => b_a_true = b_a_est + dx0[9:12]
            # dbg = b_g_true - b_g_est = dx0[12:15] => b_g_true = b_g_est + dx0[12:15]
            r_pert = r_t + dx0[0:3]
            v_pert = v_t + dx0[3:6]
            dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
            q_pert = quat_normalize(quat_mul(q_t, dq))
            b_a_pert = ba_t + dx0[9:12]
            b_g_pert = bg_t + dx0[12:15]

            state_pert = mekf_pert.initialize(r_pert, v_pert, q_pert, P0=P0.copy(),
                                               b_a=b_a_pert, b_g=b_g_pert)

            # Track Phi_total
            Phi_total = np.eye(15)

            # Propagate 1s
            for imu in imu_1s:
                a_hat_nom = imu.accel - state_nom.b_a
                w_hat_nom = imu.gyro - state_nom.b_g
                C_hat_nom = quat_to_dcm(state_nom.q_IB)

                F = mekf_nom._build_F(C_hat_nom, a_hat_nom, w_hat_nom)
                Fdt = F * dt
                Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
                Phi_total = Phi_step @ Phi_total

                state_nom = mekf_nom.predict(state_nom, imu.accel, imu.gyro, dt)
                state_pert = mekf_pert.predict(state_pert, imu.accel, imu.gyro, dt)

            # Compute actual error at t=1.002s
            # Convention: error = true - est
            # state_nom = filter estimate, state_pert = true state
            dr = state_pert.r_I - state_nom.r_I
            dv = state_pert.v_I - state_nom.v_I
            qe_est = state_nom.q_IB
            qe_true = state_pert.q_IB
            qe_conj = np.array([qe_est[0], -qe_est[1], -qe_est[2], -qe_est[3]])
            dqe = quat_mul(qe_conj, qe_true)
            if dqe[0] < 0: dqe = -dqe
            dtheta = 2.0 * dqe[1:]
            dba = state_pert.b_a - state_nom.b_a
            dbg = state_pert.b_g - state_nom.b_g

            actual_error = np.concatenate([dr, dv, dtheta, dba, dbg])
            predicted_error = Phi_total @ dx0

            # Compute relative difference per block
            for res_block_idx, res_sl in enumerate(block_slices):
                act = actual_error[res_sl]
                pred = predicted_error[res_sl]
                d = act - pred
                rel = np.linalg.norm(d) / (np.linalg.norm(pred) + 1e-15)
                rel_diff_table[init_block_idx, res_block_idx] = max(rel_diff_table[init_block_idx, res_block_idx], rel)

    # Print table
    print(f"\nRelative difference table (max over 3 axes in initial block):")
    print(f"{'Init\\Res':>10}  {'dr':>10}  {'dv':>10}  {'dtheta':>10}  {'dba':>10}  {'dbg':>10}")
    for i, name in enumerate(block_names):
        row = [f"{rel_diff_table[i, j]:10.2e}" for j in range(5)]
        print(f"{name:>10}  {'  '.join(row)}")

print("\n\n=== Column-by-column check (one axis at a time) ===")
# Also do detailed per-axis for size=0.01
size = 0.01
print(f"\nDetailed per-axis at size={size}*sigma0:")
print(f"{'Init state':>12}  {'dr':>10}  {'dv':>10}  {'dtheta':>10}  {'dba':>10}  {'dbg':>10}")

for init_block_idx, init_sl in enumerate(block_slices):
    for init_axis in range(3):
        state_idx = init_sl.start + init_axis

        mekf_nom = create_mekf15(filter_config)
        state_nom = mekf_nom.initialize(r_t, v_t, q_t, P0=P0.copy(), b_a=ba_t, b_g=bg_t)

        dx0 = np.zeros(15)
        dx0[state_idx] = size * sigmas[state_idx]

        mekf_pert = create_mekf15(filter_config)
        # Error convention: true = est + error
        r_pert = r_t + dx0[0:3]
        v_pert = v_t + dx0[3:6]
        dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
        q_pert = quat_normalize(quat_mul(q_t, dq))
        b_a_pert = ba_t + dx0[9:12]
        b_g_pert = bg_t + dx0[12:15]

        state_pert = mekf_pert.initialize(r_pert, v_pert, q_pert, P0=P0.copy(),
                                           b_a=b_a_pert, b_g=b_g_pert)

        Phi_total = np.eye(15)

        for imu in imu_1s:
            a_hat_nom = imu.accel - state_nom.b_a
            w_hat_nom = imu.gyro - state_nom.b_g
            C_hat_nom = quat_to_dcm(state_nom.q_IB)

            F = mekf_nom._build_F(C_hat_nom, a_hat_nom, w_hat_nom)
            Fdt = F * dt
            Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
            Phi_total = Phi_step @ Phi_total

            state_nom = mekf_nom.predict(state_nom, imu.accel, imu.gyro, dt)
            state_pert = mekf_pert.predict(state_pert, imu.accel, imu.gyro, dt)

        # Convention: error = true - est
        # state_nom = filter estimate, state_pert = true state
        dr = state_pert.r_I - state_nom.r_I
        dv = state_pert.v_I - state_nom.v_I
        qe_est = state_nom.q_IB
        qe_true = state_pert.q_IB
        qe_conj = np.array([qe_est[0], -qe_est[1], -qe_est[2], -qe_est[3]])
        dqe = quat_mul(qe_conj, qe_true)
        if dqe[0] < 0: dqe = -dqe
        dtheta = 2.0 * dqe[1:]
        dba = state_pert.b_a - state_nom.b_a
        dbg = state_pert.b_g - state_nom.b_g

        actual_error = np.concatenate([dr, dv, dtheta, dba, dbg])
        predicted_error = Phi_total @ dx0

        row_vals = []
        for res_block_idx, res_sl in enumerate(block_slices):
            act = actual_error[res_sl]
            pred = predicted_error[res_sl]
            d = act - pred
            rel = np.linalg.norm(d) / (np.linalg.norm(pred) + 1e-15)
            row_vals.append(f"{rel:10.2e}")

        print(f"{state_names[state_idx]:>12}  {'  '.join(row_vals)}")

# Now print the relevant F blocks from mekf15.py for comparison
print("\n\n=== F matrix blocks from mekf15.py (at t=0) ===")
mekf = create_mekf15(filter_config)
state = mekf.initialize(r_t, v_t, q_t, P0=P0.copy(), b_a=ba_t, b_g=bg_t)

# Get first IMU
imu0 = imu_1s[0]
a_hat = imu0.accel - state.b_a
w_hat = imu0.gyro - state.b_g
C_hat = quat_to_dcm(state.q_IB)

F = mekf._build_F(C_hat, a_hat, w_hat)

print(f"\nF at t=0 (first IMU step):")
print(f"a_hat: {a_hat}")
print(f"w_hat: {w_hat}")
print(f"C_hat:\n{C_hat}")

print(f"\nF[dr, dv] (should be I):\n{F[0:3, 3:6]}")
print(f"\nF[dv, dtheta] = -C @ [a_hat x]:\n{F[3:6, 6:9]}")
print(f"  Expected from formulas: -C @ skew(a_hat)")
skew_a = np.array([[0, -a_hat[2], a_hat[1]],
                   [a_hat[2], 0, -a_hat[0]],
                   [-a_hat[1], a_hat[0], 0]])
print(f"  -C @ skew(a_hat):\n{-C_hat @ skew_a}")

print(f"\nF[dv, dba] = -C:\n{F[3:6, 9:12]}")
print(f"  Expected: -C_hat\n{-C_hat}")

print(f"\nF[dtheta, dtheta] = -[w_hat x]:\n{F[6:9, 6:9]}")
skew_w = np.array([[0, -w_hat[2], w_hat[1]],
                   [w_hat[2], 0, -w_hat[0]],
                   [-w_hat[1], w_hat[0], 0]])
print(f"  Expected: -skew(w_hat)\n{-skew_w}")

print(f"\nF[dtheta, dbg] = -I:\n{F[6:9, 12:15]}")
print(f"  Expected: -I\n{-np.eye(3)}")

# Check signs in quaternion injection and bias injection
print("\n\n=== Sign conventions check ===")
print("From mekf15.py:")
print("  predict: a_hat = a_meas - b_a_hat, w_hat = w_meas - b_g_hat")
print("  _inject: b_a_est += db_a, b_g_est += db_g")
print("  _inject: q_est = q_est ⊗ [1, 0.5*dtheta]")
print("  Error definition: q_true = q_est ⊗ dq(dtheta)")

# Verify the dtheta dynamics sign
# dtheta_dot = -[w_hat x] dtheta - dbg
# If w_hat = w_meas - b_g_hat, and dbg = b_g_true - b_g_est
# Then d(b_g_hat) = db_g = b_g_true - b_g_est
# So d(b_g_est) = -dbg
# w_hat = w_meas - b_g_est = w_meas - (b_g_true - dbg) = w_meas - b_g_true + dbg
# = w_true + n_g + dbg (if w_meas = w_true + b_g_true + n_g)
# Wait, let me check the sensor model...

print("\n  Sensor model: w_meas = w_true + b_g_true + n_g")
print("  w_hat = w_meas - b_g_est = w_true + b_g_true + n_g - b_g_est")
print("  = w_true + (b_g_true - b_g_est) + n_g")
print("  = w_true + dbg + n_g")
print("  So w_hat = w_true + dbg + n_g")
print("  dtheta_dot = -[w_hat x] dtheta - dbg = -[w_true + dbg x] dtheta - dbg")
print("  Linearized: dtheta_dot = -[w_true x] dtheta - [dbg x] dtheta - dbg")
print("  For small dtheta: dtheta_dot ≈ -[w_true x] dtheta - dbg")

# Check dv dynamics
print("\n  a_meas = a_true + b_a_true + n_a (specific force)")
print("  a_hat = a_meas - b_a_est = a_true + b_a_true - b_a_est + n_a")
print("  = a_true + dba + n_a")
print("  dv_dot = -C @ [a_hat x] dtheta - C @ dba")
print("  = -C @ [a_true + dba x] dtheta - C @ dba")
print("  = -C @ [a_true x] dtheta - C @ [dba x] dtheta - C @ dba")
print("  For small dtheta: dv_dot ≈ -C @ [a_true x] dtheta - C @ dba")

# The F matrix uses a_hat and w_hat at start of step
# F[dv, dtheta] = -C @ [a_hat x]
# F[dv, dba] = -C
# F[dtheta, dtheta] = -[w_hat x]
# F[dtheta, dbg] = -I