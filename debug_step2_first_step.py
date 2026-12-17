"""
Debug the first prediction step to find F/Phi bug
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

# IMU at first step (hover)
a_meas = np.array([0.0, 0.0, -9.81])
w_meas = np.array([0.0, 0.0, 0.0])

# Create a tiny initial error
rng = np.random.default_rng(1000)
P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
P0_small = P0 * 1e-8
dx0 = rng.multivariate_normal(np.zeros(15), P0_small)

print(f"dx0: {dx0}")
print(f"  pos: {dx0[0:3]}")
print(f"  vel: {dx0[3:6]}")
print(f"  att (deg): {np.degrees(dx0[6:9])}")
print(f"  ba: {dx0[9:12]}")
print(f"  bg: {dx0[12:15]}")

# Nominal filter
mekf_nom = create_mekf15(filter_config)
state_nom = mekf_nom.initialize(r0, v0, q0, P0=P0_small.copy(), b_a=b_a0, b_g=b_g0)

# Perturbed filter
mekf_pert = create_mekf15(filter_config)
r_pert = r0 - dx0[0:3]
v_pert = v0 - dx0[3:6]
# q_pert = q0 ⊗ [1, 0.5*dx0[6:9]] so that error dq = q0^{-1} ⊗ q_pert = [1, 0.5*dx0[6:9]]
dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
q_pert = quat_normalize(quat_mul(q0, dq))
b_a_pert = b_a0 - dx0[9:12]
b_g_pert = b_g0 - dx0[12:15]
state_pert = mekf_pert.initialize(r_pert, v_pert, q_pert, P0=P0_small.copy(), b_a=b_a_pert, b_g=b_g_pert)

print(f"\n=== Before predict ===")
print(f"state_nom.r_I: {state_nom.r_I}")
print(f"state_pert.r_I: {state_pert.r_I}")
print(f"state_nom.v_I: {state_nom.v_I}")
print(f"state_pert.v_I: {state_pert.v_I}")
print(f"state_nom.q_IB: {state_nom.q_IB}")
print(f"state_pert.q_IB: {state_pert.q_IB}")
print(f"state_nom.b_a: {state_nom.b_a}")
print(f"state_pert.b_a: {state_pert.b_a}")
print(f"state_nom.b_g: {state_nom.b_g}")
print(f"state_pert.b_g: {state_pert.b_g}")

# Build F and Phi from nominal state BEFORE predict
a_hat_nom = a_meas - state_nom.b_a
w_hat_nom = w_meas - state_nom.b_g
C_hat_nom = quat_to_dcm(state_nom.q_IB)

print(f"\n=== F matrix inputs ===")
print(f"a_hat_nom: {a_hat_nom}")
print(f"w_hat_nom: {w_hat_nom}")
print(f"C_hat_nom:\n{C_hat_nom}")

F = mekf_nom._build_F(C_hat_nom, a_hat_nom, w_hat_nom)
print(f"\n=== F matrix ===")
print(f"F[0:3, 3:6] (dr/dv):\n{F[0:3, 3:6]}")
print(f"F[3:6, 6:9] (dv/dtheta):\n{F[3:6, 6:9]}")
print(f"F[3:6, 9:12] (dv/dba):\n{F[3:6, 9:12]}")
print(f"F[6:9, 6:9] (dtheta/dtheta):\n{F[6:9, 6:9]}")
print(f"F[6:9, 12:15] (dtheta/dbg):\n{F[6:9, 12:15]}")

Fdt = F * dt
Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
print(f"\n=== Phi_step ===")
print(f"Phi[0:3, 3:6]:\n{Phi_step[0:3, 3:6]}")
print(f"Phi[3:6, 6:9]:\n{Phi_step[3:6, 6:9]}")
print(f"Phi[3:6, 9:12]:\n{Phi_step[3:6, 9:12]}")
print(f"Phi[6:9, 6:9]:\n{Phi_step[6:9, 6:9]}")
print(f"Phi[6:9, 12:15]:\n{Phi_step[6:9, 12:15]}")

# Predict both
state_nom = mekf_nom.predict(state_nom, a_meas, w_meas, dt)
state_pert = mekf_pert.predict(state_pert, a_meas, w_meas, dt)

print(f"\n=== After 1 predict ===")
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

print(f"Actual error:")
print(f"  dr: {dr_actual}")
print(f"  dv: {dv_actual}")
print(f"  dtheta: {dtheta_actual} (deg: {np.degrees(dtheta_actual)})")
print(f"  dba: {dba_actual}")
print(f"  dbg: {dbg_actual}")

print(f"\nPredicted error (Phi * dx0):")
print(f"  dr: {predicted_error[0:3]}")
print(f"  dv: {predicted_error[3:6]}")
print(f"  dtheta: {predicted_error[6:9]} (deg: {np.degrees(predicted_error[6:9])})")
print(f"  dba: {predicted_error[9:12]}")
print(f"  dbg: {predicted_error[12:15]}")

print(f"\nDifference (actual - predicted):")
diff = actual_error - predicted_error
print(f"  dr: {diff[0:3]}")
print(f"  dv: {diff[3:6]}")
print(f"  dtheta: {diff[6:9]} (deg: {np.degrees(diff[6:9])})")
print(f"  dba: {diff[9:12]}")
print(f"  dbg: {diff[12:15]}")

print(f"\nRelative difference per block:")
for name, sl in [('pos', slice(0,3)), ('vel', slice(3,6)), ('att', slice(6,9)), ('ba', slice(9,12)), ('bg', slice(12,15))]:
    act = actual_error[sl]
    pred = predicted_error[sl]
    d = act - pred
    rel = np.linalg.norm(d) / (np.linalg.norm(pred) + 1e-15)
    print(f"  {name}: {rel:.4e}")

# Also check the linearized velocity update
print(f"\n=== Velocity update analysis ===")
# Nominal filter's velocity update:
C_hat = quat_to_dcm(state_nom.q_IB)
a_hat = a_meas - state_nom.b_a
a_start = C_hat @ a_hat + mekf_nom.g_I

# Quaternion update
rot_vec = 0.5 * w_hat_nom * dt
theta = np.linalg.norm(rot_vec)
if theta < 1e-12:
    dq_step = np.array([1.0, 0.0, 0.0, 0.0])
else:
    half_theta = 0.5 * theta
    dq_step = np.array([np.cos(half_theta), *(np.sin(half_theta) / theta * rot_vec)])
q_new = quat_normalize(quat_mul(state_nom.q_IB, dq_step))
C_new = quat_to_dcm(q_new)
a_end = C_new @ a_hat + mekf_nom.g_I

v_new_nom = state_nom.v_I + 0.5 * dt * (a_start + a_end)
print(f"Nominal v_new: {v_new_nom}")
print(f"Actual state_nom.v_I: {state_nom.v_I}")
print(f"Match: {np.allclose(v_new_nom, state_nom.v_I)}")

# For perturbed filter
C_hat_pert = quat_to_dcm(state_pert.q_IB)
a_hat_pert = a_meas - state_pert.b_a
a_start_pert = C_hat_pert @ a_hat_pert + mekf_pert.g_I

w_hat_pert = w_meas - state_pert.b_g
rot_vec_pert = 0.5 * w_hat_pert * dt
theta_pert = np.linalg.norm(rot_vec_pert)
if theta_pert < 1e-12:
    dq_step_pert = np.array([1.0, 0.0, 0.0, 0.0])
else:
    half_theta_pert = 0.5 * theta_pert
    dq_step_pert = np.array([np.cos(half_theta_pert), *(np.sin(half_theta_pert) / theta_pert * rot_vec_pert)])
q_new_pert = quat_normalize(quat_mul(state_pert.q_IB, dq_step_pert))
C_new_pert = quat_to_dcm(q_new_pert)
a_end_pert = C_new_pert @ a_hat_pert + mekf_pert.g_I

v_new_pert = state_pert.v_I + 0.5 * dt * (a_start_pert + a_end_pert)
print(f"Perturbed v_new: {v_new_pert}")
print(f"Actual state_pert.v_I: {state_pert.v_I}")
print(f"Match: {np.allclose(v_new_pert, state_pert.v_I)}")

# Now linearize the velocity error
# dv = v_nom - v_pert
# dv = 0.5*dt * (a_start_nom + a_end_nom - a_start_pert - a_end_pert)
# a_start = C @ a_hat + g
# C_pert = C_nom @ exp([-dtheta x]) ≈ C_nom - [dtheta x] C_nom
# a_hat_pert = a_hat_nom + db_a

# So a_start_pert ≈ (C_nom - [dtheta x] C_nom) @ (a_hat_nom + db_a) + g
# = C_nom @ a_hat_nom + C_nom @ db_a - [dtheta x] C_nom @ a_hat_nom + g
# = a_start_nom + C_nom @ db_a - [dtheta x] a_start_nom (since [dtheta x] C @ a = C @ [C^T dtheta x] a... wait)

# Actually [dtheta x] C @ a = C @ [C^T dtheta x] a only if C is orthogonal... C is DCM so yes.
# But a_start_nom = C_nom @ a_hat_nom + g, not just C_nom @ a_hat_nom
# The gravity term g doesn't rotate with C.

# So a_start_pert = a_start_nom + C_nom @ db_a - [dtheta x] (C_nom @ a_hat_nom)
# But [dtheta x] g = [dtheta x] g_I

# The F matrix has:
# dv_dot = -C @ [a_hat x] dtheta - C @ db_a
# Integrating: dv ≈ -C @ [a_hat x] dtheta * dt - C @ db_a * dt

# Let's check what the actual dv is
dv_actual_computed = v_new_nom - v_new_pert
print(f"\ndv actual (v_nom_new - v_pert_new): {dv_actual_computed}")
print(f"dv actual (from state): {dv_actual}")

# Linearized prediction:
dv_pred = -dt * (C_hat_nom @ skew_symmetric(a_hat_nom) @ dtheta_actual + C_hat_nom @ dba_actual)
# But this uses dtheta_actual which is the error AFTER the step...
# The linearization should use dtheta at START of step
dtheta_start = dx0[6:9]
dv_pred_start = -dt * (C_hat_nom @ skew_symmetric(a_hat_nom) @ dtheta_start + C_hat_nom @ dx0[9:12])
print(f"\ndv predicted from start dtheta: {dv_pred_start}")
print(f"Phi[3:6, 6:9] @ dtheta_start: {Phi_step[3:6, 6:9] @ dtheta_start}")
print(f"Phi[3:6, 9:12] @ dba_start: {Phi_step[3:6, 9:12] @ dx0[9:12]}")

# Phi_step[3:6, 6:9] should be -dt * C @ [a x]
print(f"Phi[3:6, 6:9] (actual):\n{Phi_step[3:6, 6:9]}")
print(f"-dt * C @ [a x] (expected):\n{-dt * C_hat_nom @ skew_symmetric(a_hat_nom)}")