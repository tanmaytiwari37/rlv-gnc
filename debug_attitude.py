"""
Confirm mekf15 attitude injection is q_hat = q_hat ⊗ δq (right-multiplied, body-frame error),
matching the metric dq = q_hat* ⊗ q_true.
"""
import numpy as np
from rlv_gnc.navigation.mekf15 import MEKF15, MEKFConfig
from rlv_gnc.core.quaternion import quat_mul, quat_normalize, quat_to_dcm, quat_conj

# Create a simple test
config = MEKFConfig(
    sigma_a=0.01, sigma_g=0.001,
    sigma_ba=0.0001, sigma_bg=0.00001,
    gnss_pos_std=2.0, gnss_vel_std=0.1,
    radar_std=0.5
)

mekf = MEKF15(config)

# Initialize
r0 = np.array([1000.0, 0.0, 0.0])
v0 = np.array([-50.0, 0.0, -10.0])
q0 = np.array([1.0, 0.0, 0.0, 0.0])
state = mekf.initialize(r0, v0, q0)

print(f"Initial q: {state.q_IB}")

# Apply a small attitude correction (injection)
# The _inject method does: state.q_IB = quat_normalize(quat_mul(state.q_IB, dq))
# where dq = [1, 0.5*dtheta]
dtheta = np.array([0.01, 0.02, 0.005])  # small rotation
dq = np.array([1.0, *(0.5 * dtheta)])
dq = quat_normalize(dq)

print(f"\ndq (correction): {dq}")
print(f"dq ≈ exp(0.5*dtheta) = {quat_normalize(np.array([1.0, *(0.5*dtheta)]))}")

# Manual injection (what _inject does)
q_new = quat_normalize(quat_mul(state.q_IB, dq))
print(f"\nq_new = q_old ⊗ dq = {q_new}")

# Now, what is the error quaternion convention?
# The metric computes: dqe = q_est^-1 ⊗ q_true
# If q_true = q_est ⊗ dq, then q_est^-1 ⊗ q_true = q_est^-1 ⊗ q_est ⊗ dq = dq
# So dqe = dq, and dtheta = 2*dqe[1:]

# Test: true state = estimated state ⊗ dq
q_true = quat_normalize(quat_mul(q_new, dq))  # wait, this would be q_true = q_est ⊗ dq ⊗ dq

# Let's think: if we inject dq into q_est to get q_new, then q_new = q_est ⊗ dq
# The true state that corresponds to this is q_true = q_new (if injection was correct)
# But the error definition is: q_true = q_est ⊗ dq_error
# So if we set q_true = q_est ⊗ dq, then dq_error = dq
# The metric: dqe = q_est^-1 ⊗ q_true = q_est^-1 ⊗ q_est ⊗ dq = dq

# In the filter, after injection, q_est becomes q_new = q_est_old ⊗ dq
# The true state at that moment (if injection was perfect) is q_true = q_new
# Then dqe = q_new^-1 ⊗ q_new = identity

# Let's check the metric in compute_metrics:
# qe = q_est[i]  (the filter's estimate)
# qe_conj = q_est^-1
# dqe = qe_conj ⊗ q_truth
# This computes q_est^-1 ⊗ q_true

# If the filter uses q_est = q_est ⊗ dq (right multiplication), then the error
# convention is q_true = q_est ⊗ dq_error, so dq_error = q_est^-1 ⊗ q_true
# This matches the metric!

print("\n--- Verification ---")
# Simulate a scenario
q_est = np.array([1.0, 0.0, 0.0, 0.0])
dq_error = np.array([0.9999, 0.005, -0.003, 0.001])  # small error
dq_error = quat_normalize(dq_error)
q_true = quat_normalize(quat_mul(q_est, dq_error))

print(f"q_est = {q_est}")
print(f"dq_error (true) = {dq_error}")
print(f"q_true = {q_true}")

# Metric computation
qe_conj = np.array([q_est[0], -q_est[1], -q_est[2], -q_est[3]])
dqe = quat_mul(qe_conj, q_true)
if dqe[0] < 0:
    dqe = -dqe
dtheta_computed = 2.0 * dqe[1:]

print(f"\nMetric computed dqe = {dqe}")
print(f"Metric computed dtheta = {dtheta_computed}")
print(f"Expected dtheta = {2.0 * dq_error[1:]}")

# Now test the filter injection
state = mekf.initialize(r0, v0, q0)
# Inject the same error
dx = np.zeros(15)
dx[6:9] = 2.0 * dq_error[1:]  # dtheta
state = mekf._inject(state, dx)

print(f"\nAfter _inject with dtheta = {2.0 * dq_error[1:]}")
print(f"q_est = {state.q_IB}")
print(f"q_true = {q_true}")

# Metric on injected state
qe_conj = np.array([state.q_IB[0], -state.q_IB[1], -state.q_IB[2], -state.q_IB[3]])
dqe = quat_mul(qe_conj, q_true)
if dqe[0] < 0:
    dqe = -dqe
dtheta_computed = 2.0 * dqe[1:]

print(f"Metric dqe = {dqe}")
print(f"Metric dtheta = {dtheta_computed}")

# The convention matches if dtheta_computed ≈ 0
print(f"\nConvention match: {'YES' if np.linalg.norm(dtheta_computed) < 1e-10 else 'NO'}")