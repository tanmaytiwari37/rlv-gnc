#!/usr/bin/env python
"""Debug TV-LQR control with LCvX 3-DOF trajectory as reference"""
import os

import numpy as np

from rlv_gnc.control.tv_lqr import TVLQR, TVLQRConfig
from rlv_gnc.core.config import load_config
from rlv_gnc.core.integrator import rk4_step_6dof
from rlv_gnc.core.quaternion import quat_between_vectors, quat_conj, quat_mul, quat_to_dcm
from rlv_gnc.dynamics.actuators import create_actuators
from rlv_gnc.dynamics.atmosphere import create_atmosphere
from rlv_gnc.dynamics.rigid_body_6dof import (
    IDX_OMEGA,
    IDX_POS,
    IDX_QUAT,
    IDX_VEL,
    make_initial_state,
    rigid_body_ode,
)
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
from rlv_gnc.guidance.trajectory import Trajectory

config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
config = load_config(config_path)
vehicle = config.vehicle
env = config.environment
sim_cfg = config.sim
guidance_cfg = config.guidance
control_cfg = config.control

init_alt = 200.0
init_downrange = 50.0
init_vel = np.array([-10.0, 0.0, 0.0])
r0 = np.array([init_alt, init_downrange, 0.0])
v0 = init_vel
m0 = vehicle.mass_wet
r_target = np.array([0.0, 0.0, 0.0])
v_target = np.array([0.0, 0.0, 0.0])
t_go_est = 40.0

# LCvX warm start
lcvx_cfg = LCvX3DOFConfig(N_nodes=30, max_iters=15, trust_region_initial=1.0, trust_region_min=0.01, virtual_control_weight=1e3, glide_slope_angle_deg=70.0, max_tilt_deg=30.0, solver='CLARABEL', verbose=False)
lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
lcvx_result = lcvx.solve(r0, v0, m0, r_target, v_target, t_go_est)

if not lcvx_result.get("success", False):
    print("LCvX failed!")
    exit(1)

print(f"LCvX success: tf={lcvx_result['time_nodes'][-1]:.1f}s, fuel={lcvx_result['fuel_used']:.1f}kg")

# Convert LCvX to Trajectory
# LCvX provides: time_nodes, position (3,N), velocity (3,N), thrust (3,N-1) in inertial frame, thrust_mag (N-1), mass (N)
# We need to compute quaternion from thrust direction
t_lcvx = lcvx_result['time_nodes']
pos_lcvx = lcvx_result['position']
vel_lcvx = lcvx_result['velocity']
thrust_lcvx = lcvx_result['thrust']       # (3, N-1) thrust vector in inertial frame
thrust_mag_lcvx = lcvx_result['thrust_mag']
mass_lcvx = lcvx_result['mass']
N = len(t_lcvx)

# Compute quaternion from thrust direction
# Thrust vector in inertial frame = thrust_mag * thrust_dir_I
# Body +x axis should align with thrust_dir_I
# q_IB rotates body frame to inertial frame
# So body +x in inertial = C_IB @ [1,0,0]^T = thrust_dir_I
# We can use quat_between_vectors([1,0,0], thrust_dir_I)
quat_lcvx = np.zeros((4, N))
omega_lcvx = np.zeros((3, N))  # No reference angular velocity for 3-DOF

for i in range(N-1):
    thrust_vec = thrust_lcvx[:, i]
    thrust_dir = thrust_vec / np.linalg.norm(thrust_vec)
    quat_lcvx[:, i] = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir)
# Last point
quat_lcvx[:, -1] = quat_lcvx[:, -2]

# Gimbal is zero for LCvX (attitude carries thrust direction)
gimbal_lcvx = np.zeros((3, N))

# Pad thrust_mag
thrust_mag_padded = np.append(thrust_mag_lcvx, thrust_mag_lcvx[-1])

traj_lcvx = Trajectory(t_lcvx, pos_lcvx, vel_lcvx, quat_lcvx, omega_lcvx,
                       thrust_mag_padded, gimbal_lcvx, mass_lcvx)

print(f"Trajectory: {N} nodes, t_final={t_lcvx[-1]:.1f}s")

# TV-LQR - q_des tracking with very low inner loop gains
tvlqr_cfg = TVLQRConfig(
    Q_pos=1.0, Q_vel=0.5,  # Moderate outer loop gains
    Kp_gimbal=5.0, Kd_gimbal=1.0,  # Very low q_des tracking gains
    R_thrust=0.01, R_thrust_vec=0.1,
    control_rate=control_cfg.control_rate,
    terminal_cost_boost=1.0,  # No terminal boost
)
tvlqr = TVLQR(tvlqr_cfg, vehicle, control_cfg, sim_cfg)
gains = tvlqr.compute_gains(traj_lcvx)
print(f"Computed {len(gains)} gain matrices")

# Initial state - use reference trajectory initial attitude
ref_point_0 = traj_lcvx.interpolate(0.0)
init_quat = ref_point_0.q_IB
init_omega = ref_point_0.omega_B
state = make_initial_state(
    altitude=init_alt, downrange=init_downrange, velocity=init_vel,
    attitude_deg=[0.0, 0.0, 0.0], omega=init_omega
)
state[IDX_QUAT] = init_quat

# Simulation
dt_plant = sim_cfg.dt_plant
dt_control = sim_cfg.dt_control
control_steps_per_plant = int(dt_control / dt_plant)

atmosphere = create_atmosphere(env)
actuators = create_actuators(vehicle)
ref_point_0 = traj_lcvx.interpolate(0.0)
thrust_cmd_0 = (ref_point_0.thrust - vehicle.thrust_min) / (vehicle.thrust_max - vehicle.thrust_min)
actuators.reset(thrust_init=ref_point_0.thrust, gimbal_init=ref_point_0.gimbal)

t = 0.0
plant_step = 0
thrust_cmd = thrust_cmd_0
gimbal_cmd = np.zeros(3)

# Full simulation with periodic print
print_interval = 50

for ctrl_step in range(2000):  # 40 seconds
    # Reference
    ref_point = traj_lcvx.interpolate(t)

    # State error
    r_err = state[IDX_POS] - ref_point.r_I
    v_err = state[IDX_VEL] - ref_point.v_I

    # Control update
    thrust_cmd, gimbal_cmd = tvlqr.compute_control(state, t, state)

    if ctrl_step % print_interval == 0:
        C_IB = quat_to_dcm(state[IDX_QUAT])
        x_body_I = C_IB[:, 0]
        tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))

        # Attitude error vs q_ref
        q_curr = state[IDX_QUAT]
        q_ref = ref_point.q_IB
        q_err = quat_mul(quat_conj(q_curr), q_ref)
        if q_err[0] < 0:
            q_err = -q_err
        att_err_body = 2.0 * q_err[1:]

        omega_curr = state[IDX_OMEGA]
        omega_ref = ref_point.omega_B
        omega_err_body = omega_ref - omega_curr

        gimbal_fb_y = tvlqr.Kp_gimbal * att_err_body[1] + tvlqr.Kd_gimbal * omega_err_body[1]
        gimbal_fb_x = -(tvlqr.Kp_gimbal * att_err_body[2] + tvlqr.Kd_gimbal * omega_err_body[2])

        print(f"t={t:5.1f}s: pos_err={r_err[1]:+8.2f}m  vel_err={v_err[1]:+7.2f}m/s  alt_err={r_err[0]:+6.2f}m  tilt={tilt:5.1f}deg  att_err_yaw={np.degrees(att_err_body[2]):+6.2f}deg  gimbal_fb_x={np.degrees(gimbal_fb_x):+6.1f}deg  gimbal_x={np.degrees(gimbal_cmd[0]):+6.1f}deg  thrust={thrust_cmd*(vehicle.thrust_max-vehicle.thrust_min)+vehicle.thrust_min:.0f}N")

    # Run plant steps for this control interval
    for _ in range(control_steps_per_plant):
        alt = max(state[IDX_POS][0], 0.0)
        rho = atmosphere.get_density(alt)
        wind = atmosphere.get_wind(alt)
        thrust_actual, gimbal_actual = actuators.step(thrust_cmd, gimbal_cmd, dt_plant)
        control_input = np.array([thrust_cmd, gimbal_cmd[0], gimbal_cmd[1], gimbal_cmd[2]])
        state = rk4_step_6dof(rigid_body_ode, state, control_input, dt_plant, t=t, vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind, thrust_actual=thrust_actual, gimbal_actual=gimbal_actual)
        t += dt_plant
        plant_step += 1

        if alt <= 0.1:
            break

    if alt <= 0.1:
        break

# Final state
ref_point = traj_lcvx.interpolate(t)
r_err = state[IDX_POS] - ref_point.r_I
v_err = state[IDX_VEL] - ref_point.v_I
C_IB = quat_to_dcm(state[IDX_QUAT])
x_body_I = C_IB[:, 0]
tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))
speed = np.linalg.norm(state[IDX_VEL])
print(f"\nFinal: t={t:.1f}s  pos={state[IDX_POS]}  vel={state[IDX_VEL]}  tilt={tilt:.1f}deg  speed={speed:.1f}m/s")
print(f"  pos_err={r_err}  vel_err={v_err}")
print(f"  Downrange error: {abs(r_err[1]):.1f}m")

# Check if landed
if state[IDX_POS][0] <= 1.0:
    print(f"LANDED! Downrange error: {abs(r_err[1]):.1f}m")