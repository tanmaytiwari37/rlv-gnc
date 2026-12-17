"""
Debug error accumulation over multiple steps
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

# Initial state
r0 = np.array([1000.0, 0.0, 300.0])
v0 = np.array([-50.0, 0.0, -10.0])
q0 = np.array([1.0, 0.0, 0.0, 0.0])
b_a0 = np.zeros(3)
b_g0 = np.zeros(3)

# IMU sequence with maneuver
n_steps = 100  # Just first 100 steps (0.2s)
imu_sequence = []
for i in range(n_steps):
    t = i * dt
    thrust_mag = 9.81
    pitch_rate = 0.1 * np.sin(0.5 * t)
    yaw_rate = 0.02 * np.sin(0.2 * t)
    a_meas = np.array([0.0, 0.0, -thrust_mag])
    w_meas = np.array([0.0, pitch_rate, yaw_rate])
    imu_sequence.append((t, a_meas, w_meas))

# Small initial error
rng = np.random.default_rng(1000)
P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
P0_small = P0 * 1e-8
dx0 = rng.multivariate_normal(np.zeros(15), P0_small)

print(f"dx0: {dx0}")

# Nominal filter
mekf_nom = create_mekf15(filter_config)
state_nom = mekf_nom.initialize(r0, v0, q0, P0=P0_small.copy(), b_a=b_a0, b_g=b_g0)

# Perturbed filter
mekf_pert = create_mekf15(filter_config)
r_pert = r0 - dx0[0:3]
v_pert = v0 - dx0[3:6]
dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
q_pert = quat_normalize(quat_mul(q0, dq))
b_a_pert = b_a0 - dx0[9:12]
b_g_pert = b_g0 - dx0[12:15]
state_pert = mekf_pert.initialize(r_pert, v_pert, q_pert, P0=P0_small.copy(), b_a=b_a_pert, b_g=b_g_pert)

Phi_total = np.eye(15)

print(f"\nStep-by-step error evolution:")
print(f"{'Step':>4} {'t':>6} {'rel_pos':>10} {'rel_vel':>10} {'rel_att':>10} {'|dx_actual|':>12} {'|dx_pred|':>12}")

for i, (t, a_meas, w_meas) in enumerate(imu_sequence):
    # Build F and Phi from nominal state
    a_hat_nom = a_meas - state_nom.b_a
    w_hat_nom = w_meas - state_nom.b_g
    C_hat_nom = quat_to_dcm(state_nom.q_IB)

    F = mekf_nom._build_F(C_hat_nom, a_hat_nom, w_hat_nom)
    Fdt = F * dt
    Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
    Phi_total = Phi_step @ Phi_total

    # Predict both
    state_nom = mekf_nom.predict(state_nom, a_meas, w_meas, dt)
    state_pert = mekf_pert.predict(state_pert, a_meas, w_meas, dt)

    # Compute actual error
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

    if i % 10 == 0 or i < 5:
        rel_pos = np.linalg.norm(actual_error[0:3] - predicted_error[0:3]) / (np.linalg.norm(predicted_error[0:3]) + 1e-15)
        rel_vel = np.linalg.norm(actual_error[3:6] - predicted_error[3:6]) / (np.linalg.norm(predicted_error[3:6]) + 1e-15)
        rel_att = np.linalg.norm(actual_error[6:9] - predicted_error[6:9]) / (np.linalg.norm(predicted_error[6:9]) + 1e-15)
        norm_actual = np.linalg.norm(actual_error)
        norm_pred = np.linalg.norm(predicted_error)
        print(f"{i:4d} {t:6.3f} {rel_pos:10.2e} {rel_vel:10.2e} {rel_att:10.2e} {norm_actual:12.2e} {norm_pred:12.2e}")

# Final comparison
print(f"\nFinal (step {n_steps-1}):")
for name, sl in [('pos', slice(0,3)), ('vel', slice(3,6)), ('att', slice(6,9)), ('ba', slice(9,12)), ('bg', slice(12,15))]:
    act = actual_error[sl]
    pred = predicted_error[sl]
    d = act - pred
    rel = np.linalg.norm(d) / (np.linalg.norm(pred) + 1e-15)
    print(f"  {name}: rel={rel:.4e}, act_norm={np.linalg.norm(act):.2e}, pred_norm={np.linalg.norm(pred):.2e}")