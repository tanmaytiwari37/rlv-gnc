"""
Debug the integration mismatch between plant (RK4) and filter (trapezoidal)
"""
import numpy as np
from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul, quat_normalize, quat_conj
from rlv_gnc.dynamics.rigid_body_6dof import rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA, IDX_MASS
from rlv_gnc.core.integrator import rk4_step_6dof

cfg = load_config()

# Sensor config with zero noise/bias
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

filter_config = SensorConfig(
    imu_rate=500.0,
    accel_noise=cfg.sensors.accel_noise,
    gyro_noise=cfg.sensors.gyro_noise,
    accel_bias_rw=cfg.sensors.accel_bias_rw,
    gyro_bias_rw=cfg.sensors.gyro_bias_rw,
    gnss_rate=cfg.sensors.gnss_rate,
    gnss_pos_noise=cfg.sensors.gnss_pos_noise,
    gnss_vel_noise=cfg.sensors.gnss_vel_noise,
    radar_rate=cfg.sensors.radar_rate,
    radar_noise=cfg.sensors.radar_noise,
)

# Run simulation WITHOUT truth_log first, to get the initial state
result = simulate_landing(cfg, seed=0, truth_log=False)
print(f"Simulation passed: {result.passed}")

# Now run with truth_log but let's also get the plant states directly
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

# Get the plant's actual initial state (at t=0) by re-running one plant step
from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
from rlv_gnc.guidance.trajectory import Trajectory
from rlv_gnc.control.cascade import CascadeController, CascadeConfig
from rlv_gnc.dynamics.atmosphere import create_atmosphere
from rlv_gnc.dynamics.actuators import create_actuators
from rlv_gnc.core.quaternion import quat_to_dcm, quat_between_vectors

vehicle = cfg.vehicle
env = cfg.environment
control_cfg = cfg.control
sim_cfg = cfg.sim
guidance_cfg = cfg.guidance

# LCvX
lcvx_cfg = LCvX3DOFConfig(N_nodes=100, max_iters=guidance_cfg.max_iters_cold,
    trust_region_initial=guidance_cfg.trust_region_initial,
    trust_region_min=guidance_cfg.trust_region_min,
    virtual_control_weight=guidance_cfg.virtual_control_weight,
    glide_slope_angle_deg=guidance_cfg.glide_slope_angle_deg,
    max_tilt_deg=guidance_cfg.max_tilt_deg,
    max_omega_deg_s=guidance_cfg.max_omega_deg_s,
    solver="CLARABEL", verbose=False)

r0 = np.array([sim_cfg.init_altitude, 0.0, sim_cfg.init_downrange])
v0 = np.array(sim_cfg.init_velocity)
m0 = vehicle.mass_wet
r_tgt = np.array([10.0, 0.0, 0.0])
v_tgt = np.array([-0.75, 0.0, 0.0])
t_go = 42.0

lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
lcvx_res = lcvx.solve(r0, v0, m0, r_tgt, v_tgt, t_go)

tn, pos, vel, mass = lcvx_res['time_nodes'], lcvx_res['position'], lcvx_res['velocity'], lcvx_res['mass']
ref = Trajectory.from_lcvx_solution(lcvx_res)

rp0 = ref.interpolate(0.0)
init_q = rp0.q_IB
init_pitch = np.degrees(2.0 * init_q[2])
init_yaw = np.degrees(2.0 * init_q[1])

x0 = make_initial_state(sim_cfg.init_altitude, sim_cfg.init_downrange,
    np.array(sim_cfg.init_velocity), (0., init_pitch, init_yaw), (0.,0.,0.), vehicle.mass_wet)

print(f"Plant initial state (t=0):")
print(f"  r = {x0[IDX_POS]}")
print(f"  v = {x0[IDX_VEL]}")
print(f"  q = {x0[IDX_QUAT]}")

# Now simulate one plant step
dt_p = sim_cfg.dt_plant
atm = create_atmosphere(env)
act = create_actuators(vehicle)
th_mag_0 = ref.thrust[0]
act.reset(thrust_init=th_mag_0, gimbal_init=np.zeros(3))
th_cmd = (th_mag_0 - vehicle.thrust_min) / (vehicle.thrust_max - vehicle.thrust_min)
gim_cmd = np.zeros(3)

# Control step 0
rp = ref.interpolate(0.0)
th_cmd, gim_cmd = cfg.control  # No, need controller
# Just use the reference thrust and zero gimbal for first step
# Actually the controller computes this
cascade_cfg = CascadeConfig(
    omega_outer=0.1, omega_inner=0.7, zeta_inner=0.8,
    control_rate=control_cfg.control_rate,
    gimbal_rate_max_deg_s=vehicle.gimbal_rate_max_deg_s,
    max_tilt_deg=30.0, terminal_altitude=10.0, v_td=-0.75, k_v=1.0, k_iv=0.25
)
ctrl = CascadeController(cascade_cfg, vehicle, control_cfg, sim_cfg)
ctrl.set_reference_trajectory(ref)

th_cmd, gim_cmd = ctrl.compute_control(x0, 0.0, x0)
th_cmd = np.clip(th_cmd, 0.0, 1.0)

print(f"\nFirst control: th_cmd={th_cmd:.4f}, gim_cmd={gim_cmd}")

# Plant step
th_act, gim_act = act.step(th_cmd, gim_cmd, dt_p)
alt = max(x0[IDX_POS][0], 0.0)
rho = atm.get_density(alt)
wind = atm.get_wind(alt)
u = np.array([th_cmd, gim_cmd[0], gim_cmd[1], gim_cmd[2]])
x1 = rk4_step_6dof(rigid_body_ode, x0, u, dt_p, t=0,
    vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
    thrust_actual=th_act, gimbal_actual=gim_act)

print(f"\nPlant state after 1 step (t=0.002):")
print(f"  r = {x1[IDX_POS]}")
print(f"  v = {x1[IDX_VEL]}")
print(f"  q = {x1[IDX_QUAT]}")
print(f"  omega = {x1[IDX_OMEGA]}")

# Compare with truth_log[0] (t=0.002)
print(f"\nTruth log[0] (t=0.002):")
print(f"  r = {r_I_truth[0]}")
print(f"  v = {v_I_truth[0]}")
print(f"  q = {q_truth[0]}")
print(f"  omega = {omega_B_truth[0]}")

print(f"\nDifference:")
print(f"  dr = {x1[IDX_POS] - r_I_truth[0]}")
print(f"  dv = {x1[IDX_VEL] - v_I_truth[0]}")
# Quaternion difference
q1 = x1[IDX_QUAT]
q2 = q_truth[0]
dq = quat_mul(quat_conj(q1), q2)
if dq[0] < 0: dq = -dq
dtheta = 2.0 * dq[1:]
print(f"  dtheta = {dtheta} (deg={np.degrees(np.linalg.norm(dtheta)):.2e})")

# Now let's compute the specific force at t=0 for the filter
# The plant's a_I at t=0 is xdot[IDX_VEL]
u_for_ode = np.array([th_cmd, gim_cmd[0], gim_cmd[1], gim_cmd[2]])
xdot0 = rigid_body_ode(x0, u_for_ode, 0, vehicle, env, rho, wind, th_act, gim_act)
a_I_0 = xdot0[IDX_VEL]
print(f"\nPlant a_I at t=0: {a_I_0}")

# The filter uses IMU measurement at t=0.002
# IMU measures specific force over [0, 0.002]
# But our sensor generates IMU at t=0.002 using a_I at t=0.002
# This is a sample timing mismatch!

# Let's check what a_I is at t=0.002
print(f"Plant a_I at t=0.002 (from truth_log): {a_I_truth[0]}")
print(f"Difference a_I(0.002) - a_I(0) = {a_I_truth[0] - a_I_0}")

# The IMU measurement at t=0.002 should represent the average over [0, 0.002]
# But the sensor code uses a_I at exactly t=0.002
# This is a half-step offset!

# For zero-noise test, the filter should use the SAME a_I as the plant
# Let's check the filter's prediction with IMU at t=0.002

# Filter: a_meas = specific_force_B = C_BI @ (a_I - g_I)
# At t=0.002, truth q is q_truth[0], a_I is a_I_truth[0]
C_BI = quat_to_dcm(q_truth[0]).T
gravity_I = np.array([-9.81, 0.0, 0.0])
specific_force_B = C_BI @ (a_I_truth[0] - gravity_I)
print(f"\nspecific_force_B at t=0.002: {specific_force_B}")

# Filter's a_hat = a_meas (since bias=0)
# v_hat_dot = C_IB @ a_hat + g_I
# If filter's q = q_truth[0], then v_hat_dot = a_I_truth[0]
# This matches the plant's a_I at t=0.002

# But the plant state at t=0.002 was propagated using a_I that varied over [0, 0.002]
# The filter uses constant a_hat over the step
# This is the integration method mismatch: RK4 vs trapezoidal with constant input

# Let's verify: filter predict with imu_meas[0] at t=0.002
# Filter state before predict: x0 (at t=0)
# Filter predict advances to t=0.002 using a_hat from imu_meas[0]
# Plant state at t=0.002: x1

# For zero-noise test, we should initialize filter at t=0 with x0
# Then use IMU measurements generated from the plant's actual trajectory
# But the IMU measurements in our sensor suite are generated from truth_log (which is the plant's state at t=0.002, 0.004, ...)
# So the first IMU measurement corresponds to the interval [0, 0.002] but uses a_I at t=0.002

# This is the core timing mismatch!
# The sensor should generate IMU at t=0.001 (midpoint) using a_I at t=0.001
# Or we should generate IMU at t=0.002 using average of a_I over [0, 0.002]

# For a perfect zero-noise test, we need the IMU measurement to exactly match
# what the filter's integration method expects.

# Let's check what the filter's trapezoidal method uses:
# a_start = C_IB @ a_hat + g_I (at start of step, t=0)
# a_end = C_new @ a_hat + g_I (at end of step, t=0.002)
# v_new = v + 0.5*dt*(a_start + a_end)
# This uses a_hat constant over the step, but evaluates C at start and end

# The plant's RK4 uses the actual varying a_I over the step

# For perfect match with zero noise, we would need:
# 1. Sensor generates IMU using a_I at midpoint (t=0.001)
# 2. Filter uses that to propagate from t=0 to t=0.002
# But even then, RK4 vs trapezoidal won't match perfectly for nonlinear dynamics

# The question: is the ~1e-6 drift at t=0.042 due to integration method mismatch or a bug?
# Let's check if the filter's predict uses the correct a_hat for the first step