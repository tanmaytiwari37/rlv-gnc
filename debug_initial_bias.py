"""
Confirm the initial gyro-bias estimate is drawn consistently with P0's gyro-bias block
(b_hat0 = b_true0 + sample from P0), and that true turn-on bias σ in sensors.py
equals the P0 gyro-bias σ.
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.core.quaternion import quat_to_dcm

cfg = load_config()

# Check P0 gyro-bias sigma
P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
print(f"P0 gyro-bias diagonal: {P0[12,12]:.2e}")
print(f"P0 gyro-bias std: {np.sqrt(P0[12,12]):.2e} rad/s")
print(f"P0 gyro-bias std: {np.degrees(np.sqrt(P0[12,12]))/3600:.2e} deg/hr")

# Check sensor config turn-on bias (gyro_bias_rw is random walk, not turn-on bias)
# The sensors.py initializes bias to zero: self._gyro_bias = np.zeros(3)
# There's no explicit turn-on bias in sensors.py
print(f"\nsensors.py initial bias: zeros")
print(f"sensors.py gyro_bias_rw: {cfg.sensors.gyro_bias_rw:.2e} rad/s/√s")
print(f"  This is random walk, not turn-on bias")

# Check true bias at first IMU step
result = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
truth_log = result.truth_log

sensor_config = cfg.sensors
suite = SensorSuite(sensor_config, seed=0)

t_truth = truth_log['t']
r_I_truth = truth_log['r_I']
v_I_truth = truth_log['v_I']
q_truth = truth_log['q']
omega_B_truth = truth_log['omega_B']
a_I_truth = truth_log['a_I']

# Get first IMU step
i = 0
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
ba, bg = suite.get_biases()

print(f"\nAt first IMU step (t={t:.3f}):")
print(f"  True accel bias: {ba}")
print(f"  True gyro bias: {bg}")
print(f"  Gyro bias std: {np.linalg.norm(bg):.2e} rad/s")

# The true bias after first step is just the first random walk step
# gyro_bias_rw_std = cfg.sensors.gyro_bias_rw * sqrt(dt_imu)
gyro_bias_rw_std = cfg.sensors.gyro_bias_rw * np.sqrt(0.002)
print(f"\nExpected gyro bias std after 1 step: {gyro_bias_rw_std:.2e} rad/s")

# Now check the FIX 1 initialization
# The filter initializes with b_g = bg_t - dx0[12:15]
# where dx0[12:15] ~ N(0, P0_bg) with P0_bg = 1e-6
# and bg_t is the true bias at first IMU step

# So filter's initial gyro bias estimate = true_bias - sample_from_P0
# The error in initial estimate = sample_from_P0 ~ N(0, 1e-6)
# This matches the P0 assumption!

print(f"\nFIX 1 initialization:")
print(f"  Filter bg_est = true_bg - dx0_bg")
print(f"  Initial bg error = dx0_bg ~ N(0, 1e-6)")
print(f"  This is consistent with P0!")

# But the true bias at t=0 (before any IMU steps) is ZERO in sensors.py
# The first IMU step at t=0.002 applies the first random walk step
# So the true bias at truth_log[0] (t=0.002) is ~N(0, gyro_bias_rw_std^2)
# NOT N(0, P0_bg)!

print(f"\nMISMATCH:")
print(f"  True bias at truth_log[0] ~ N(0, {gyro_bias_rw_std**2:.2e})")
print(f"  P0 assumes initial bias error ~ N(0, {1e-6:.2e})")
print(f"  P0 std = {np.sqrt(1e-6):.2e} rad/s")
print(f"  True bias std at t=0.002 = {gyro_bias_rw_std:.2e} rad/s")
print(f"  Ratio = {np.sqrt(1e-6)/gyro_bias_rw_std:.1f}x")