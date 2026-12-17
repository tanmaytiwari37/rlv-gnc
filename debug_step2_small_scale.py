"""
Step 2: Propagation-only test with SMALL scale
- Test if nonlinearity is causing the Phi vs actual mismatch
- Use different scales of P0
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.navigation.mekf15 import create_mekf15, MEKF15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize, quat_conj

cfg = load_config()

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

dt = 0.002
n_steps_10s = int(10.0 / dt)

r0 = np.array([1000.0, 0.0, 300.0])
v0 = np.array([-50.0, 0.0, -10.0])
q0 = np.array([1.0, 0.0, 0.0, 0.0])
b_a0 = np.zeros(3)
b_g0 = np.zeros(3)

imu_sequence = []
for i in range(n_steps_10s):
    t = i * dt
    if t < 2.0:
        thrust_mag = 9.81
    elif t < 5.0:
        thrust_mag = 9.81 + 5.0 * (t - 2.0) / 3.0
    else:
        thrust_mag = 14.81

    if t < 3.0:
        pitch_rate = 0.1 * np.sin(0.5 * t)
    else:
        pitch_rate = 0.0

    yaw_rate = 0.02 * np.sin(0.2 * t)

    a_meas = np.array([0.0, 0.0, -thrust_mag])
    w_meas = np.array([0.0, pitch_rate, yaw_rate])

    imu_sequence.append((t, a_meas, w_meas))

scales = [1.0, 0.1, 0.01, 0.001, 0.0001]
n_seeds = 5  # Fewer seeds for speed
block_names = ['pos', 'vel', 'att', 'ba', 'bg']
block_slices = [slice(0,3), slice(3,6), slice(6,9), slice(9,12), slice(12,15)]

for scale in scales:
    print(f"\n{'='*60}")
    print(f"Scale: {scale} (P0 * {scale**2})")
    print(f"{'='*60}")

    all_rel_diffs = np.zeros((n_seeds, 5))

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed + 1000)

        P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
        P0_scaled = P0 * (scale**2)

        dx0 = rng.multivariate_normal(np.zeros(15), P0_scaled)

        # Nominal filter
        mekf_nom = create_mekf15(filter_config)
        state_nom = mekf_nom.initialize(r0, v0, q0, P0=P0_scaled.copy(), b_a=b_a0, b_g=b_g0)

        # Perturbed filter
        mekf_pert = create_mekf15(filter_config)

        r_pert = r0 - dx0[0:3]
        v_pert = v0 - dx0[3:6]
        # q_pert = q0 ⊗ [1, 0.5*dx0[6:9]] so that error dq = q0^{-1} ⊗ q_pert = [1, 0.5*dx0[6:9]]
        dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
        q_pert = quat_normalize(quat_mul(q0, dq))
        b_a_pert = b_a0 - dx0[9:12]
        b_g_pert = b_g0 - dx0[12:15]

        state_pert = mekf_pert.initialize(r_pert, v_pert, q_pert, P0=P0_scaled.copy(), b_a=b_a_pert, b_g=b_g_pert)

        Phi_total = np.eye(15)

        for i, (t, a_meas, w_meas) in enumerate(imu_sequence):
            a_hat_nom = a_meas - state_nom.b_a
            w_hat_nom = w_meas - state_nom.b_g
            C_hat_nom = quat_to_dcm(state_nom.q_IB)

            F = mekf_nom._build_F(C_hat_nom, a_hat_nom, w_hat_nom)
            Fdt = F * dt
            Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
            Phi_total = Phi_step @ Phi_total

            state_nom = mekf_nom.predict(state_nom, a_meas, w_meas, dt)
            state_pert = mekf_pert.predict(state_pert, a_meas, w_meas, dt)

        dr = state_nom.r_I - state_pert.r_I
        dv = state_nom.v_I - state_pert.v_I

        qe_nom = state_nom.q_IB
        qe_pert = state_pert.q_IB
        qe_conj = np.array([qe_nom[0], -qe_nom[1], -qe_nom[2], -qe_nom[3]])
        dqe = quat_mul(qe_conj, qe_pert)
        if dqe[0] < 0: dqe = -dqe
        dtheta = 2.0 * dqe[1:]

        dba = state_nom.b_a - state_pert.b_a
        dbg = state_nom.b_g - state_pert.b_g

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

    print(f"Relative difference:")
    for b_idx, name in enumerate(block_names):
        rel_diffs = all_rel_diffs[:, b_idx]
        print(f"  {name:4s}: mean={np.mean(rel_diffs):.4e}, max={np.max(rel_diffs):.4e}")

print("\n\n=== CONCLUSION ===")
print("If relative difference -> 0 as scale -> 0, F/Phi is correct (nonlinearity)")
print("If relative difference stays large as scale -> 0, F/Phi has a bug")