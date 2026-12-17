"""
Step 2: Propagation-only test - FILTER-ONLY dynamics
- No plant involved - just test the filter's own linearization
- Initialize filter at some state
- Run two filters: one nominal, one perturbed
- Compare actual perturbation evolution with Phi * dx0
- This isolates F/Phi accuracy from plant integration mismatch
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.navigation.mekf15 import create_mekf15, MEKF15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize, quat_conj

cfg = load_config()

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

# Create a reference IMU profile (constant acceleration + rotation)
# Use something that exercises the F matrix
dt = 0.002
n_steps_10s = int(10.0 / dt)

# Create a representative IMU sequence that matches typical flight
# We'll use a simple profile: constant specific force + constant angular velocity
# This gives us a known trajectory we can use for both filters

# Initial conditions
r0 = np.array([1000.0, 0.0, 300.0])  # UEN
v0 = np.array([-50.0, 0.0, -10.0])
q0 = np.array([1.0, 0.0, 0.0, 0.0])  # Level
b_a0 = np.zeros(3)
b_g0 = np.zeros(3)

# IMU measurements (specific force and angular velocity in body frame)
# Simulate a trajectory with some maneuver
imu_sequence = []
for i in range(n_steps_10s):
    t = i * dt
    # Thrust profile: starts at hover, then ramps
    if t < 2.0:
        thrust_mag = 9.81  # hover
    elif t < 5.0:
        thrust_mag = 9.81 + 5.0 * (t - 2.0) / 3.0  # ramp up
    else:
        thrust_mag = 14.81  # constant higher thrust

    # Pitch maneuver: rotate about y-axis
    if t < 3.0:
        pitch_rate = 0.1 * np.sin(0.5 * t)
    else:
        pitch_rate = 0.0

    # Small yaw oscillation
    yaw_rate = 0.02 * np.sin(0.2 * t)

    # Specific force in body frame (thrust along -z in body = +z in UEN when level)
    # With pitch, thrust vector tilts
    # For simplicity, use body-frame specific force
    a_meas = np.array([0.0, 0.0, -thrust_mag])  # Accelerometer measures -a_body
    w_meas = np.array([0.0, pitch_rate, yaw_rate])  # Body rates

    imu_sequence.append((t, a_meas, w_meas))

print(f"IMU sequence: {len(imu_sequence)} steps")

# Now run the test: compare perturbed vs nominal filter propagation
n_seeds = 20
block_names = ['pos', 'vel', 'att', 'ba', 'bg']
block_slices = [slice(0,3), slice(3,6), slice(6,9), slice(9,12), slice(12,15)]

all_rel_diffs = np.zeros((n_seeds, 5))
all_nees_blocks = np.zeros((n_seeds, 5))

for seed in range(n_seeds):
    rng = np.random.default_rng(seed + 1000)

    # P0 from config (nominal scale)
    P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)

    # Sample initial error from P0
    dx0 = rng.multivariate_normal(np.zeros(15), P0)

    # Create nominal filter
    mekf_nom = create_mekf15(filter_config)
    state_nom = mekf_nom.initialize(r0, v0, q0, P0=P0.copy(), b_a=b_a0, b_g=b_g0)

    # Create perturbed filter
    mekf_pert = create_mekf15(filter_config)

    # Perturb initial state
    r_pert = r0 - dx0[0:3]
    v_pert = v0 - dx0[3:6]
    # q_pert = q0 ⊗ [1, 0.5*dx0[6:9]] so that error dq = q0^{-1} ⊗ q_pert = [1, 0.5*dx0[6:9]]
    dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
    q_pert = quat_normalize(quat_mul(q0, dq))
    b_a_pert = b_a0 - dx0[9:12]
    b_g_pert = b_g0 - dx0[12:15]

    state_pert = mekf_pert.initialize(r_pert, v_pert, q_pert, P0=P0.copy(), b_a=b_a_pert, b_g=b_g_pert)

    # Track Phi for nominal filter
    Phi_total = np.eye(15)

    # Propagate both filters with SAME IMU measurements
    for i, (t, a_meas, w_meas) in enumerate(imu_sequence):
        # Nominal filter: build F and propagate
        a_hat_nom = a_meas - state_nom.b_a
        w_hat_nom = w_meas - state_nom.b_g
        C_hat_nom = quat_to_dcm(state_nom.q_IB)

        F = mekf_nom._build_F(C_hat_nom, a_hat_nom, w_hat_nom)
        Fdt = F * dt
        Phi_step = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)
        Phi_total = Phi_step @ Phi_total

        # Propagate both
        state_nom = mekf_nom.predict(state_nom, a_meas, w_meas, dt)
        state_pert = mekf_pert.predict(state_pert, a_meas, w_meas, dt)

    # At t=10s, compute actual error between perturbed and nominal
    dr = state_nom.r_I - state_pert.r_I
    dv = state_nom.v_I - state_pert.v_I

    qe_nom = state_nom.q_IB
    qe_pert = state_pert.q_IB
    qe_conj = np.array([qe_nom[0], -qe_nom[1], -qe_nom[2], -qe_nom[3]])
    dqe = quat_mul(qe_conj, qe_pert)
    if dqe[0] < 0:
        dqe = -dqe
    dtheta = 2.0 * dqe[1:]

    dba = state_nom.b_a - state_pert.b_a
    dbg = state_nom.b_g - state_pert.b_g

    actual_error = np.concatenate([dr, dv, dtheta, dba, dbg])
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

    # NEES at 10s (using nominal filter's P)
    P_10s = state_nom.P
    try:
        for b_idx, sl in enumerate(block_slices):
            block_P = P_10s[sl, sl]
            block_error = actual_error[sl]
            nees_block = block_error @ np.linalg.inv(block_P) @ block_error
            all_nees_blocks[seed, b_idx] = nees_block
    except np.linalg.LinAlgError:
        pass

# Report results
print("\n" + "="*70)
print("STEP 2: PROPAGATION-ONLY TEST (FILTER DYNAMICS ONLY)")
print("="*70)
print(f"Seeds: {n_seeds}, Steps: {n_steps_10s} (dt={dt}s)")

print("\n--- Relative difference: ||actual - Phi*dx0|| / ||Phi*dx0|| ---")
for b_idx, name in enumerate(block_names):
    rel_diffs = all_rel_diffs[:, b_idx]
    print(f"  {name:4s}: mean={np.mean(rel_diffs):.4e}, max={np.max(rel_diffs):.4e}, min={np.min(rel_diffs):.4e}")

print("\n--- NEES at 10s per block (expected=3.0) ---")
for b_idx, name in enumerate(block_names):
    nees = all_nees_blocks[:, b_idx]
    print(f"  {name:4s}: mean={np.mean(nees):.2f}, ratio={np.mean(nees)/3.0:.2f}x")

# Check if Phi matches the actual propagation
print("\n--- Phi vs Actual Propagation Check ---")
mean_rel_diff = np.mean(all_rel_diffs, axis=0)
max_rel_diff = np.max(all_rel_diffs, axis=0)

for b_idx, name in enumerate(block_names):
    print(f"  {name:4s}: mean_rel_diff={mean_rel_diff[b_idx]:.4e}, max_rel_diff={max_rel_diff[b_idx]:.4e}")

print("\n--- Summary ---")
if np.all(mean_rel_diff < 1e-4):
    print("PASS: Phi propagation matches actual error propagation (within 1e-4)")
else:
    print("FAIL: Significant mismatch between Phi and actual propagation")
    print("  This indicates F matrix or Phi computation is incorrect")

# Also check: what is the actual error magnitude?
print("\n--- Actual error magnitudes at 10s (first seed) ---")
rng = np.random.default_rng(1000)
dx0 = rng.multivariate_normal(np.zeros(15), P0)
print(f"dx0: pos={np.linalg.norm(dx0[0:3]):.2e}, vel={np.linalg.norm(dx0[3:6]):.2e}, att={np.degrees(np.linalg.norm(dx0[6:9])):.2e} deg")

# Re-run first seed to get actual error
mekf_nom = create_mekf15(filter_config)
state_nom = mekf_nom.initialize(r0, v0, q0, P0=P0.copy(), b_a=b_a0, b_g=b_g0)
mekf_pert = create_mekf15(filter_config)
dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
q_pert = quat_normalize(quat_mul(q0, dq_conj))
state_pert = mekf_pert.initialize(r0 - dx0[0:3], v0 - dx0[3:6], q_pert, P0=P0.copy(), b_a=-dx0[9:12], b_g=-dx0[12:15])

for i, (t, a_meas, w_meas) in enumerate(imu_sequence):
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

print(f"Actual error at 10s: pos={np.linalg.norm(dr):.2e}, vel={np.linalg.norm(dv):.2e}, att={np.degrees(np.linalg.norm(dtheta)):.2e} deg")
print(f"Predicted error: pos={np.linalg.norm(predicted_error[0:3]):.2e}, vel={np.linalg.norm(predicted_error[3:6]):.2e}, att={np.degrees(np.linalg.norm(predicted_error[6:9])):.2e} deg")