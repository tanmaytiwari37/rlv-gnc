"""
Step 1: Timing fixes and zero-noise test
a. Remove duplicate first truth-log sample
b. Align filter state and truth at same time stamp
c. Zero-noise test
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize, quat_conj

cfg = load_config()

# First, let's examine the truth log more carefully
result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
truth_log = result.truth_log

t_truth = truth_log['t']
print(f"Original truth log:")
print(f"  len: {len(t_truth)}")
print(f"  t[0]: {t_truth[0]:.6f}")
print(f"  t[1]: {t_truth[1]:.6f}")
print(f"  t[2]: {t_truth[2]:.6f}")
print(f"  t[-1]: {t_truth[-1]:.6f}")

# Check for duplicates
_, counts = np.unique(t_truth, return_counts=True)
dupes = np.sum(counts > 1)
print(f"  Duplicates: {dupes}")

# Remove duplicate at t=0.002 (keep first occurrence)
# Actually, the issue is that truth_log starts at t=0.002, not t=0
# Let's check what the initial state should be
print(f"\nInitial state from sim config:")
print(f"  init_altitude: {cfg.sim.init_altitude}")
print(f"  init_downrange: {cfg.sim.init_downrange}")
print(f"  init_velocity: {cfg.sim.init_velocity}")

# The truth log is logged after each plant step
# Plant step dt = 0.002, so first plant step goes from t=0 to t=0.002
# The truth log at t=0.002 is the state AFTER the first plant step
# We need t=0 state (before any plant step)

# Let's regenerate with a modified truth log that includes t=0
# Or we can just use the initial state from config

# For now, let's understand the current timing:
# truth_log[0] = state at t=0.002 (after 1 plant step)
# truth_log[1] = state at t=0.002 (DUPLICATE - logged again?)
# truth_log[2] = state at t=0.004

# The duplicate at index 1 seems to be because the truth logging condition
# "while t >= next_truth_t - dt_p/2" fires twice for the first step

# Let's verify by looking at the landing_sim.py truth logging logic
# It logs when t >= next_truth_t - dt_p/2
# At t=0.002 (after first plant step), next_truth_t starts at 0.0
# So 0.002 >= 0.0 - 0.001 = True, logs at t=0.002, next_truth_t = 0.002
# Then loop continues, but wait - the loop only runs plant steps
# Let me check: the while loop is "while t < 90.0 and x[IDX_POS][0] > 0.0:"
# t starts at 0, then t += dt_p (0.002) at line 238
# So first iteration: t=0.002, then truth logging fires
# Second iteration: t=0.004, truth logging fires at 0.002 and 0.004?
# Actually, the inner while loop: while t >= next_truth_t - dt_p/2
# At t=0.002, next_truth_t=0.0: 0.002 >= -0.001 -> True, log, next_truth_t=0.002
# Then check again: 0.002 >= 0.002 - 0.001 = 0.001 -> True, log AGAIN at 0.002, next_truth_t=0.004
# Then check: 0.002 >= 0.004 - 0.001 = 0.003 -> False
# So it logs TWICE at t=0.002!

# This is the bug in landing_sim.py truth logging!
# The condition should be strict: t >= next_truth_t - 1e-12 (not - dt_p/2)
# Or use if instead of while for the first step

# For the fix, we need to either:
# 1. Fix landing_sim.py truth logging
# 2. Or post-process the truth log to remove duplicates and add t=0

print("\n--- Post-processing truth log to remove duplicates and add t=0 ---")

# Remove duplicates (keep first)
unique_indices = np.where(np.concatenate(([True], np.diff(t_truth) > 1e-12)))[0]
t_unique = t_truth[unique_indices]
r_I_unique = truth_log['r_I'][unique_indices]
v_I_unique = truth_log['v_I'][unique_indices]
q_unique = truth_log['q'][unique_indices]
omega_B_unique = truth_log['omega_B'][unique_indices]
a_I_unique = truth_log['a_I'][unique_indices]
mass_unique = truth_log['mass'][unique_indices]

print(f"After removing duplicates:")
print(f"  len: {len(t_unique)}")
print(f"  t[0]: {t_unique[0]:.6f}")
print(f"  t[1]: {t_unique[1]:.6f}")
print(f"  t[-1]: {t_unique[-1]:.6f}")

# Check spacing
dt = np.diff(t_unique)
print(f"  dt min: {np.min(dt):.6f}")
print(f"  dt max: {np.max(dt):.6f}")
print(f"  dt mean: {np.mean(dt):.6f}")
print(f"  All close to 0.002: {np.allclose(dt, 0.002)}")

# Now we need to prepend t=0 state
# The state at t=0 is the initial condition from config
# But the simulation uses LCvX reference trajectory initial attitude
# Let's get the exact initial state from the simulation

# Actually, the simulation's make_initial_state is called with:
# sim_cfg.init_altitude, sim_cfg.init_downrange, init_velocity, (0., init_pitch, init_yaw)
from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state
from rlv_gnc.guidance.trajectory import Trajectory
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig

# We can't easily get it without re-running, but we know:
# r0 = [1000.0, 0.0, 300.0] (altitude, downrange)
# v0 = [-50.0, 0.0, -10.0]
# q0 from reference trajectory at t=0

# Let's just use the config values and assume level attitude
# The reference trajectory initial attitude is computed from LCvX solution
# But for small perturbations, level is close enough

# Actually, let's look at the first truth state
print(f"\nFirst truth state (t=0.002):")
print(f"  r: {r_I_unique[0]}")
print(f"  v: {v_I_unique[0]}")
print(f"  q: {q_unique[0]}")

# The initial state at t=0 would be very close
# For zero-noise test, we can initialize filter at truth_log[0] (t=0.002)
# and compare to truth at same timestamps

# But the key timing fix is: filter predict() advances state from t to t+dt
# So if filter state is at time t, after predict with dt, it represents t+dt
# The IMU measurement at time t should be used to predict from t to t+dt

# Current code in step_11_mekf.py:
# - Initialize at truth_log[0] (t=0.002)
# - Loop over imu_meas[1:], each with time t
# - predict(state, imu.accel, imu.gyro, 0.002) advances state to t+0.002
# - Then compare to truth at t (truth_log[idx] where idx matches t)
# - This is WRONG: state is at t+0.002, truth is at t

# Fix: Compare to truth at t+0.002, or initialize at t=0 and use imu_meas[0] to predict to t=0.002

# Let's test the zero-noise test with proper timing