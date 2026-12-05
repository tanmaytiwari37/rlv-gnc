import numpy as np
from rlv_gnc.core.config import load_config
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
from rlv_gnc.guidance.trajectory import Trajectory
from rlv_gnc.core.quaternion import quat_between_vectors, quat_to_dcm
from rlv_gnc.control.tv_lqr import TVLQR, TVLQRConfig
from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA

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

# LCvX
lcvx_cfg = LCvX3DOFConfig(
    N_nodes=30,
    max_iters=15,
    trust_region_initial=1.0,
    trust_region_min=0.01,
    virtual_control_weight=1e3,
    glide_slope_angle_deg=70.0,
    max_tilt_deg=30.0,
    solver='CLARABEL',
    verbose=False,
)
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

# Compute omega from quat diff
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
    Q_pos=2.0,
    Q_vel=0.5,
    Kp_att=5.0,
    Kd_att=2.0,
    R_thrust=1.0,
    R_thrust_vec=1.0,
    control_rate=control_cfg.control_rate,
)
tvlqr = TVLQR(tvlqr_cfg, vehicle, control_cfg, sim_cfg)
gains = tvlqr.compute_gains(traj_6dof)

# Check at t=0
ref_point_0 = traj_6dof.interpolate(0.0)
print('Reference at t=0:')
print('  r_I:', ref_point_0.r_I)
print('  v_I:', ref_point_0.v_I)
print('  thrust:', ref_point_0.thrust)
print('  mass:', ref_point_0.mass)
print('  q_IB:', ref_point_0.q_IB)
print('  gimbal:', ref_point_0.gimbal)

# Initial state (true state)
init_quat = ref_point_0.q_IB
init_omega = ref_point_0.omega_B
state = make_initial_state(
    altitude=init_alt,
    downrange=init_downrange,
    velocity=init_vel,
    attitude_deg=[0.0, 0.0, 0.0],
    omega=init_omega
)
state[IDX_QUAT] = init_quat

print()
print('Initial state:')
print('  pos:', state[IDX_POS])
print('  vel:', state[IDX_VEL])
print('  quat:', state[IDX_QUAT])
print('  omega:', state[IDX_OMEGA])

# Compute control at t=0
thrust_cmd, gimbal_cmd = tvlqr.compute_control(state, 0.0, state)
print()
print('Control at t=0:')
print('  thrust_cmd:', thrust_cmd)
print('  gimbal_cmd:', gimbal_cmd)
print('  thrust_cmd * T_max:', thrust_cmd * vehicle.thrust_max)
print('  gimbal_cmd deg:', np.degrees(gimbal_cmd))

# Debug the control law computation
print()
print('=== DEBUG CONTROL LAW ===')
# Error state
r_err = state[IDX_POS] - ref_point_0.r_I
v_err = state[IDX_VEL] - ref_point_0.v_I
x_err = np.concatenate([r_err, v_err])
print('Position error:', r_err)
print('Velocity error:', v_err)
print('x_err:', x_err)

# Gain
idx = 0
K = gains[idx]
print('K shape:', K.shape)
print('K:', K)

# Control correction
a_cmd_correction = -K @ x_err
print('a_cmd_correction:', a_cmd_correction)

# Reference acceleration
thrust_accel_ref = ref_point_0.thrust / ref_point_0.mass
a_ref_I = np.array([
    thrust_accel_ref,
    thrust_accel_ref * ref_point_0.gimbal[0],
    thrust_accel_ref * ref_point_0.gimbal[1]
])
a_ref_I[0] -= 9.81
print('thrust_accel_ref:', thrust_accel_ref)
print('a_ref_I:', a_ref_I)

# Total desired net acceleration
a_des_I = a_ref_I + a_cmd_correction
print('a_des_I (before clip):', a_des_I)

# Clip
thrust_accel_min = vehicle.thrust_min / ref_point_0.mass
thrust_accel_max = vehicle.thrust_max / ref_point_0.mass
g = 9.81
max_net_accel_xy = thrust_accel_max
a_des_I[0] = np.clip(a_des_I[0], thrust_accel_min - g, thrust_accel_max - g)
a_des_I[1] = np.clip(a_des_I[1], -max_net_accel_xy, max_net_accel_xy)
a_des_I[2] = np.clip(a_des_I[2], -max_net_accel_xy, max_net_accel_xy)
print('a_des_I (after clip):', a_des_I)
print('  bounds x: [{:.1f}, {:.1f}]'.format(thrust_accel_min - g, thrust_accel_max - g))
print('  bounds y,z: [{:.1f}, {:.1f}]'.format(-max_net_accel_xy, max_net_accel_xy))

# Inner loop: desired thrust direction
g_vec = np.array([-9.81, 0.0, 0.0])
thrust_accel_des_I = a_des_I - g_vec
thrust_accel_mag = np.linalg.norm(thrust_accel_des_I)
thrust_dir_des_I = thrust_accel_des_I / thrust_accel_mag
print('thrust_accel_des_I:', thrust_accel_des_I)
print('thrust_accel_mag:', thrust_accel_mag)
print('thrust_dir_des_I:', thrust_dir_des_I)

# Current body x-axis in inertial
q = state[IDX_QUAT]
C_IB = quat_to_dcm(q)
x_body_I = C_IB[:, 0]
print('x_body_I:', x_body_I)

# Attitude error
att_err_vec = np.cross(x_body_I, thrust_dir_des_I)
print('att_err_vec (inertial):', att_err_vec)

# Attitude error in body frame
att_err_body = C_IB.T @ att_err_vec
print('att_err_body:', att_err_body)

# Desired body rates
omega = state[IDX_OMEGA]
omega_err = -omega
omega_des_body = tvlqr.Kp_att * att_err_body + tvlqr.Kd_att * (C_IB.T @ omega_err)
print('omega_des_body:', omega_des_body)

# Desired thrust direction in body frame
thrust_dir_des_B = C_IB.T @ thrust_dir_des_I
thrust_dir_des_B = thrust_dir_des_B / np.linalg.norm(thrust_dir_des_B)
print('thrust_dir_des_B:', thrust_dir_des_B)

# Gimbal from desired thrust direction
gimbal_x_des = thrust_dir_des_B[1]
gimbal_y_des = thrust_dir_des_B[2]
gimbal_z_des = 0.0
print('gimbal_x_des, gimbal_y_des:', gimbal_x_des, gimbal_y_des)

# Thrust command
thrust_des = thrust_accel_mag * ref_point_0.mass
thrust_range = vehicle.thrust_max - vehicle.thrust_min
thrust_cmd_calc = (thrust_des - vehicle.thrust_min) / thrust_range
print('thrust_des:', thrust_des)
print('thrust_cmd_calc:', thrust_cmd_calc)