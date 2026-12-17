#!/usr/bin/env python
"""Debug TV-LQR control with q_des tracking - full simulation"""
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
from rlv_gnc.guidance.scvx_6dof import SCvX6DOF, SCvX6DOFConfig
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

# SCvX 6-DOF - 1 iteration
scvx_cfg = SCvX6DOFConfig(
    N_nodes=50, max_iters=1, trust_region_pos_vel=100.0, trust_region_att_omega=1.0,
    trust_region_shrink=0.95, trust_region_grow=1.0,
    glide_slope_angle_deg=70.0, max_tilt_deg=30.0, max_omega_deg_s=20.0,
    virtual_control_weight=1e6, thrust_smooth_weight=10.0, converge_tol=1e-4,
    solver='CLARABEL', verbose=False
)

q_target = np.array([1.0, 0.0, 0.0, 0.0])
omega_target = np.array([0.0, 0.0, 0.0])
q0 = np.array([1.0, 0.0, 0.0, 0.0])
omega0 = np.array([0.0, 0.0, 0.0])

scvx = SCvX6DOF(scvx_cfg, vehicle, env, guidance_cfg)
scvx_result = scvx.solve(r0, v0, q0, omega0, m0, r_target, v_target, q_target, omega_target, t_go_est, lcvx_result=lcvx_result)

# Convert SCvX to Trajectory
t_scvx = scvx_result['time_nodes']
pos_scvx = scvx_result['position']
vel_scvx = scvx_result['velocity']
quat_scvx = scvx_result['quaternion']
omega_scvx = scvx_result['omega']
thrust_scvx = scvx_result['thrust']
thrust_mag_scvx = scvx_result['thrust_mag']
mass_scvx = scvx_result['mass']
N = len(t_scvx)
gimbal_scvx = np.zeros((3, N))
thrust_mag_padded = np.append(thrust_mag_scvx, thrust_mag_scvx[-1])

traj_6dof = Trajectory(t_scvx, pos_scvx, vel_scvx, quat_scvx, omega_scvx,
                       thrust_mag_padded, gimbal_scvx, mass_scvx)

# TV-LQR - q_des tracking architecture with working gains from previous session
tvlqr_cfg = TVLQRConfig(
    Q_pos=10.0, Q_vel=5.0,
    Kp_gimbal=200.0, Kd_gimbal=50.0,  # q_des tracking gains that achieved 52m downrange
    R_thrust=0.01, R_thrust_vec=0.1,
    control_rate=control_cfg.control_rate,
)
tvlqr = TVLQR(tvlqr_cfg, vehicle, control_cfg, sim_cfg)
gains = tvlqr.compute_gains(traj_6dof)

# Initial state
ref_point_0 = traj_6dof.interpolate(0.0)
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
ref_point_0 = traj_6dof.interpolate(0.0)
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
    ref_point = traj_6dof.interpolate(t)

    # State error
    r_err = state[IDX_POS] - ref_point.r_I
    v_err = state[IDX_VEL] - ref_point.v_I

    # Outer loop
    x_err = np.concatenate([r_err, v_err])
    idx = int(t * tvlqr.config.control_rate)
    idx = min(idx, len(gains) - 1)
    K = gains[idx]
    a_cmd_correction = -K @ x_err

    # Reference net acceleration
    C_IB_ref = ref_point.C_IB()
    thrust_vec_ref_I = C_IB_ref @ np.array([ref_point.thrust, 0.0, 0.0])
    thrust_accel_ref_I = thrust_vec_ref_I / ref_point.mass
    g_vec = np.array([-9.81, 0.0, 0.0])
    a_ref_I = thrust_accel_ref_I + g_vec

    a_des_I = a_ref_I + a_cmd_correction

    # Clip
    thrust_accel_min = vehicle.thrust_min / ref_point.mass
    thrust_accel_max = vehicle.thrust_max / ref_point.mass
    g = 9.81
    thrust_accel_ref_mag = ref_point.thrust / ref_point.mass
    gimbal_max_rad = np.radians(vehicle.gimbal_max_deg)
    max_lateral_thrust_accel = thrust_accel_ref_mag * np.sin(gimbal_max_rad)
    max_net_accel_xy = max_lateral_thrust_accel

    a_des_I_clipped = a_des_I.copy()
    a_des_I_clipped[0] = np.clip(a_des_I[0], thrust_accel_min - g, thrust_accel_max - g)
    a_des_I_clipped[1] = np.clip(a_des_I[1], -max_net_accel_xy, max_net_accel_xy)
    a_des_I_clipped[2] = np.clip(a_des_I[2], -max_net_accel_xy, max_net_accel_xy)

    # Control update
    thrust_cmd, gimbal_cmd = tvlqr.compute_control(state, t, state)

    if ctrl_step % print_interval == 0:
        C_IB = quat_to_dcm(state[IDX_QUAT])
        x_body_I = C_IB[:, 0]
        tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))

        # Attitude error vs q_des
        q_curr = state[IDX_QUAT]
        thrust_accel_des_I = a_des_I_clipped - g_vec
        thrust_dir_des_I = thrust_accel_des_I / np.linalg.norm(thrust_accel_des_I)
        q_des = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I)

        q_err = quat_mul(quat_conj(q_curr), q_des)
        if q_err[0] < 0:
            q_err = -q_err
        att_err_body = 2.0 * q_err[1:]

        omega_curr = state[IDX_OMEGA]
        omega_des = ref_point.omega_B
        omega_err_body = omega_des - omega_curr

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
ref_point = traj_6dof.interpolate(t)
r_err = state[IDX_POS] - ref_point.r_I
v_err = state[IDX_VEL] - ref_point.v_I
C_IB = quat_to_dcm(state[IDX_QUAT])
x_body_I = C_IB[:, 0]
tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))
speed = np.linalg.norm(state[IDX_VEL])
print(f"\nFinal: t={t:.1f}s  pos={state[IDX_POS]}  vel={state[IDX_VEL]}  tilt={tilt:.1f}deg  speed={speed:.1f}m/s")
print(f"  pos_err={r_err}  vel_err={v_err}")
print(f"  Downrange error: {abs(r_err[1]):.1f}m")