import numpy as np

from rlv_gnc.control.tv_lqr import TVLQR, TVLQRConfig
from rlv_gnc.core.config import load_config
from rlv_gnc.core.integrator import rk4_step_6dof
from rlv_gnc.core.quaternion import quat_between_vectors, quat_to_dcm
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

config = load_config('../configs/vehicle.yaml')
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

lcvx_cfg = LCvX3DOFConfig(N_nodes=30, max_iters=15, trust_region_initial=1.0, trust_region_min=0.01, virtual_control_weight=1e3, glide_slope_angle_deg=70.0, max_tilt_deg=30.0, solver='CLARABEL', verbose=False)
lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
result = lcvx.solve(r0, v0, m0, r_target, v_target, t_go_est)

# Build 6-DOF trajectory
t_3dof = result['time_nodes']
pos_3dof = result['position']
vel_3dof = result['velocity']
thrust_vec = result['thrust']
thrust_mag = result['thrust_mag']
mass_3dof = result['mass']
N = len(t_3dof)

quat_3dof = np.zeros((4, N))
omega_3dof = np.zeros((3, N))
gimbal_3dof = np.zeros((3, N))
x_body_B = np.array([1.0, 0.0, 0.0])

for i in range(N):
    if i < N - 1:
        T = thrust_vec[:, i]
        T_mag = thrust_mag[i]
    else:
        T = thrust_vec[:, -1]
        T_mag = thrust_mag[-1]

    if T_mag > 1e-3:
        thrust_dir_I = T / T_mag
        quat_3dof[:, i] = quat_between_vectors(x_body_B, thrust_dir_I)
        gimbal_3dof[:, i] = 0.0
    else:
        quat_3dof[:, i] = np.array([1.0, 0.0, 0.0, 0.0])
        gimbal_3dof[:, i] = 0.0

for i in range(N - 1):
    q0 = quat_3dof[:, i]
    q1 = quat_3dof[:, i + 1]
    dt = t_3dof[i + 1] - t_3dof[i]
    if dt > 0:
        q0_conj = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q0_conj
        q_delta = np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])
        if q_delta[0] > 0:
            omega_3dof[:, i] = 2.0 * q_delta[1:] / dt
        else:
            omega_3dof[:, i] = -2.0 * q_delta[1:] / dt

omega_3dof[:, -1] = omega_3dof[:, -2]
gimbal_3dof[:, -1] = gimbal_3dof[:, -2]
thrust_mag_padded = np.append(thrust_mag, thrust_mag[-1])

traj_6dof = Trajectory(t_3dof, pos_3dof, vel_3dof, quat_3dof, omega_3dof,
                       thrust_mag_padded, gimbal_3dof, mass_3dof)

# TV-LQR
tvlqr_cfg = TVLQRConfig(
    Q_pos=3.0, Q_vel=1.0, Kp_att=50.0, Kd_att=20.0,
    Kp_gimbal=2.0, Kd_gimbal=0.5,
    R_thrust=1.0, R_thrust_vec=1.0,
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

# Manually trace through compute_control at t=1.0s
dt_plant = sim_cfg.dt_plant
dt_control = sim_cfg.dt_control
control_steps_per_plant = int(dt_control / dt_plant)
t = 0.0
plant_step = 0
thrust_cmd = (ref_point_0.thrust - vehicle.thrust_min) / (vehicle.thrust_max - vehicle.thrust_min)
gimbal_cmd = np.zeros(3)

atmosphere = create_atmosphere(env)
actuators = create_actuators(vehicle)
actuators.reset(thrust_init=ref_point_0.thrust, gimbal_init=ref_point_0.gimbal)

for _ in range(50 * control_steps_per_plant):
    alt = max(state[IDX_POS][0], 0.0)
    rho = atmosphere.get_density(alt)
    wind = atmosphere.get_wind(alt)
    thrust_actual, gimbal_actual = actuators.step(thrust_cmd, gimbal_cmd, dt_plant)
    control_input = np.array([thrust_cmd, gimbal_cmd[0], gimbal_cmd[1], gimbal_cmd[2]])
    state = rk4_step_6dof(rigid_body_ode, state, control_input, dt_plant, t=t, vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind, thrust_actual=thrust_actual, gimbal_actual=gimbal_actual)
    t += dt_plant

# Now trace compute_control
ref_point = traj_6dof.interpolate(t)
nav_state = state

print(f't={t:.3f}s')
print(f'state pos: {state[IDX_POS]}')
print(f'ref pos: {ref_point.r_I}')
print(f'pos_err: {state[IDX_POS] - ref_point.r_I}')
print(f'state vel: {state[IDX_VEL]}')
print(f'ref vel: {ref_point.v_I}')
print(f'vel_err: {state[IDX_VEL] - ref_point.v_I}')

# Outer loop
r_err = nav_state[IDX_POS] - ref_point.r_I
v_err = nav_state[IDX_VEL] - ref_point.v_I
x_err = np.concatenate([r_err, v_err])
idx = int(t * tvlqr.config.control_rate)
idx = min(idx, len(gains) - 1)
K = gains[idx]
a_cmd_correction = -K @ x_err
print(f'K: {K}')
print(f'a_cmd_correction: {a_cmd_correction}')

# Reference net acceleration
C_IB_ref = ref_point.C_IB()
thrust_vec_ref_I = C_IB_ref @ np.array([ref_point.thrust, 0.0, 0.0])
thrust_accel_ref_I = thrust_vec_ref_I / ref_point.mass
g_vec = np.array([-9.81, 0.0, 0.0])
a_ref_I = thrust_accel_ref_I + g_vec
print(f'a_ref_I: {a_ref_I}')

a_des_I = a_ref_I + a_cmd_correction
print(f'a_des_I (before clip): {a_des_I}')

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
print(f'a_des_I (clipped): {a_des_I_clipped}')

# Inner loop
thrust_accel_des_I = a_des_I_clipped - g_vec
thrust_accel_mag = np.linalg.norm(thrust_accel_des_I)
thrust_dir_des_I = thrust_accel_des_I / thrust_accel_mag
print(f'thrust_dir_des_I: {thrust_dir_des_I}')

x_body_B = np.array([1.0, 0.0, 0.0])
q_des = quat_between_vectors(x_body_B, thrust_dir_des_I)
q_curr = nav_state[IDX_QUAT]
print(f'q_curr: {q_curr}')
print(f'q_des: {q_des}')

C_IB = quat_to_dcm(q_curr)
print('C_IB (body to inertial):')
print(C_IB)
print(f'body x in inertial: {C_IB[:, 0]}')
print(f'body y in inertial: {C_IB[:, 1]}')
print(f'body z in inertial: {C_IB[:, 2]}')

thrust_dir_des_B = C_IB.T @ thrust_dir_des_I
thrust_dir_des_B = thrust_dir_des_B / np.linalg.norm(thrust_dir_des_B)
print(f'thrust_dir_des_B: {thrust_dir_des_B}')
gimbal_ff_x = thrust_dir_des_B[1]
gimbal_ff_y = thrust_dir_des_B[2]
print(f'gimbal_ff_x: {gimbal_ff_x:.4f} ({np.degrees(gimbal_ff_x):.2f} deg)')
print(f'gimbal_ff_y: {gimbal_ff_y:.4f} ({np.degrees(gimbal_ff_y):.2f} deg)')

# Attitude error
q_curr_conj = np.array([q_curr[0], -q_curr[1], -q_curr[2], -q_curr[3]])
w1, x1, y1, z1 = q_curr_conj
w2, x2, y2, z2 = q_des
q_err = np.array([
    w1*w2 - x1*x2 - y1*y2 - z1*z2,
    w1*x2 + x1*w2 + y1*z2 - z1*y2,
    w1*y2 - x1*z2 + y1*w2 + z1*x2,
    w1*z2 + x1*y2 - y1*x2 + z1*w2
])
if q_err[0] >= 0:
    att_err_body = 2.0 * q_err[1:]
else:
    att_err_body = -2.0 * q_err[1:]
print(f'att_err_body: {att_err_body} ({np.degrees(att_err_body)} deg)')

omega_curr = nav_state[IDX_OMEGA]
omega_des = ref_point.omega_B
omega_err_body = omega_des - omega_curr
print(f'omega_err_body: {omega_err_body}')

gimbal_fb_y = tvlqr.Kp_gimbal * att_err_body[1] + tvlqr.Kd_gimbal * omega_err_body[1]
gimbal_fb_x = -(tvlqr.Kp_gimbal * att_err_body[2] + tvlqr.Kd_gimbal * omega_err_body[2])
print(f'gimbal_fb_x: {gimbal_fb_x:.4f} ({np.degrees(gimbal_fb_x):.2f} deg)')
print(f'gimbal_fb_y: {gimbal_fb_y:.4f} ({np.degrees(gimbal_fb_y):.2f} deg)')

gimbal_x_des = gimbal_ff_x + gimbal_fb_x
gimbal_y_des = gimbal_ff_y + gimbal_fb_y
print(f'gimbal_x_des: {gimbal_x_des:.4f} ({np.degrees(gimbal_x_des):.2f} deg)')
print(f'gimbal_y_des: {gimbal_y_des:.4f} ({np.degrees(gimbal_y_des):.2f} deg)')