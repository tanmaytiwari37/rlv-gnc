"""
Debug first step with non-zero angular velocity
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

# IMU with non-zero angular velocity (pitch rate)
a_meas = np.array([0.0, 0.0, -9.81])
w_meas = np.array([0.0, 0.1, 0.0])  # 0.1 rad/s pitch rate

# Create a tiny initial error
rng = np.random.default_rng(1000)
P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
P0_small = P0 * 1e-8
dx0 = rng.multivariate_normal(np.zeros(15), P0_small)

print(f"dx0[6:9] (att): {dx0[6:9]}")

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

# Build F and Phi from nominal state BEFORE predict
a_hat_nom = a_meas - state_nom.b_a
w_hat_nom = w_meas - state_nom.b_g
C_hat_nom = quat_to_dcm(state_nom.q_IB)

print(f"\nw_hat_nom: {w_hat_nom}")

F = mekf_nom._build_F(C_hat_nom, a_hat_nom, w_hat_nom)
print(f"\nF[6:9, 6:9] (dtheta/dtheta):\n{F[6:9, 6:9]}")
print(f"F[6:9, 12:15] (dtheta/dbg):\n{F[6:9, 12:15]}")

Fdt = F * dt
Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
print(f"\nPhi_step[6:9, 6:9]:\n{Phi_step[6:9, 6:9]}")
print(f"Phi_step[6:9, 12:15]:\n{Phi_step[6:9, 12:15]}")

# Predict both
state_nom = mekf_nom.predict(state_nom, a_meas, w_meas, dt)
state_pert = mekf_pert.predict(state_pert, a_meas, w_meas, dt)

# Actual error
dr_actual = state_nom.r_I - state_pert.r_I
dv_actual = state_nom.v_I - state_pert.v_I

qe_nom = state_nom.q_IB
qe_pert = state_pert.q_IB
qe_conj = np.array([qe_nom[0], -qe_nom[1], -qe_nom[2], -qe_nom[3]])
dqe = quat_mul(qe_conj, qe_pert)
if dqe[0] < 0: dqe = -dqe
dtheta_actual = 2.0 * dqe[1:]

dba_actual = state_nom.b_a - state_pert.b_a
dbg_actual = state_nom.b_g - state_pert.b_g

actual_error = np.concatenate([dr_actual, dv_actual, dtheta_actual, dba_actual, dbg_actual])
predicted_error = Phi_step @ dx0

print(f"\nActual dtheta: {dtheta_actual}")
print(f"Predicted dtheta: {predicted_error[6:9]}")
print(f"dx0[6:9]: {dx0[6:9]}")
print(f"dx0[12:15]: {dx0[12:15]}")

print(f"\nDifference:")
diff = actual_error - predicted_error
print(f"  dtheta: {diff[6:9]}")

for name, sl in [('pos', slice(0,3)), ('vel', slice(3,6)), ('att', slice(6,9)), ('ba', slice(9,12)), ('bg', slice(12,15))]:
    act = actual_error[sl]
    pred = predicted_error[sl]
    d = act - pred
    rel = np.linalg.norm(d) / (np.linalg.norm(pred) + 1e-15)
    print(f"  {name}: rel={rel:.4e}")

# Also test the exact quaternion exponential
print(f"\n=== Quaternion exponential check ===")
# Exact rotation quaternion
rot_vec = w_hat_nom * dt
theta = np.linalg.norm(rot_vec)
if theta < 1e-12:
    dq_exact = np.array([1.0, 0.0, 0.0, 0.0])
else:
    half_theta = 0.5 * theta
    dq_exact = np.array([np.cos(half_theta), *(np.sin(half_theta) / theta * rot_vec)])
print(f"dq_exact: {dq_exact}")

# Nominal quaternion after step
q_new_nom = quat_normalize(quat_mul(q0, dq_exact))
print(f"q_new_nom: {q_new_nom}")

# Perturbed quaternion after step (with w_hat_pert = w_meas - b_g_pert)
w_hat_pert = w_meas - b_g_pert
rot_vec_pert = w_hat_pert * dt
theta_pert = np.linalg.norm(rot_vec_pert)
if theta_pert < 1e-12:
    dq_exact_pert = np.array([1.0, 0.0, 0.0, 0.0])
else:
    half_theta_pert = 0.5 * theta_pert
    dq_exact_pert = np.array([np.cos(half_theta_pert), *(np.sin(half_theta_pert) / theta_pert * rot_vec_pert)])
q_new_pert = quat_normalize(quat_mul(q_pert, dq_exact_pert))
print(f"q_new_pert: {q_new_pert}")

# Exact error quaternion
qe_conj_nom = np.array([q_new_nom[0], -q_new_nom[1], -q_new_nom[2], -q_new_nom[3]])
dqe_exact = quat_mul(qe_conj_nom, q_new_pert)
if dqe_exact[0] < 0: dqe_exact = -dqe_exact
dtheta_exact = 2.0 * dqe_exact[1:]
print(f"Exact dtheta: {dtheta_exact}")
print(f"Actual dtheta: {dtheta_actual}")
print(f"Match: {np.allclose(dtheta_exact, dtheta_actual)}")

# Linearized prediction
print(f"\nLinearized dtheta: {predicted_error[6:9]}")
print(f"Error: {np.linalg.norm(dtheta_exact - predicted_error[6:9])}")