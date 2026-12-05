import numpy as np
from rlv_gnc.core.config import load_config
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
from rlv_gnc.guidance.trajectory import Trajectory
from rlv_gnc.core.quaternion import quat_between_vectors, quat_to_dcm
from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state, rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA, IDX_MASS, compute_inertia
from rlv_gnc.dynamics.atmosphere import create_atmosphere

config = load_config('../configs/vehicle.yaml')
vehicle = config.vehicle
env = config.environment
sim_cfg = config.sim
guidance_cfg = config.guidance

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
    N_nodes=30, max_iters=15, trust_region_initial=1.0, trust_region_min=0.01,
    virtual_control_weight=1e3, glide_slope_angle_deg=70.0, max_tilt_deg=30.0,
    solver='CLARABEL', verbose=False,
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

thrust_mag_padded = np.append(thrust_mag, thrust_mag[-1])
traj_6dof = Trajectory(t_3dof, pos_3dof, vel_3dof, quat_3dof, np.zeros((3,N)),
                       thrust_mag_padded, np.zeros((3,N)), mass_3dof)

# Initial state
ref_point_0 = traj_6dof.interpolate(0.0)
init_quat = ref_point_0.q_IB
init_omega = ref_point_0.omega_B
state = make_initial_state(
    altitude=init_alt, downrange=init_downrange, velocity=init_vel,
    attitude_deg=[0.0, 0.0, 0.0], omega=init_omega
)
state[IDX_QUAT] = init_quat

print("Initial state:")
print(f"  pos: {state[IDX_POS]}")
print(f"  vel: {state[IDX_VEL]}")
print(f"  quat: {state[IDX_QUAT]}")
print(f"  omega: {state[IDX_OMEGA]}")
print(f"  mass: {state[IDX_MASS]}")

# Compute moments at t=0
q = state[IDX_QUAT]
C_IB = quat_to_dcm(q)
print(f"\nDCM (body to inertial):")
print(C_IB)
print(f"Body x in inertial: {C_IB[:, 0]}")

# Thrust vector in body frame (gimbal=0)
thrust_vec_B = np.array([ref_point_0.thrust, 0.0, 0.0])
print(f"Thrust vec body: {thrust_vec_B}")
thrust_vec_I = C_IB @ thrust_vec_B
print(f"Thrust vec inertial: {thrust_vec_I}")
print(f"Expected thrust vec inertial: {ref_point_0.thrust_vec_I()}")

# Engine offset
r_T_B = np.array(vehicle.engine_offset)
print(f"Engine offset body: {r_T_B}")

# Thrust moment
M_thrust_B = np.cross(r_T_B, thrust_vec_B)
print(f"Thrust moment body: {M_thrust_B}")

# Aerodynamic forces
alt = state[IDX_POS][0]
rho = 1.225  # at 200m
v_I = state[IDX_VEL]
v_rel_I = v_I - np.array([0.0, 0.0, 0.0])  # no wind
v_rel_B = C_IB.T @ v_rel_I
v_rel_mag = np.linalg.norm(v_rel_B)
print(f"v_rel_B: {v_rel_B}")
print(f"v_rel_mag: {v_rel_mag}")

# Drag in body frame
S_ref = vehicle.S_ref
C_A = np.array(vehicle.C_A)
drag_B = -0.5 * rho * v_rel_mag * S_ref * C_A * v_rel_B
print(f"Drag body: {drag_B}")

# CP offset
r_CP_B = np.array(vehicle.cp_offset)
print(f"CP offset body: {r_CP_B}")

# Aerodynamic moment
M_aero_B = np.cross(r_CP_B, drag_B)
print(f"Aero moment body: {M_aero_B}")

# Total moment
M_total_B = M_thrust_B + M_aero_B
print(f"Total moment body: {M_total_B}")

# Inertia
I_B = compute_inertia(state[IDX_MASS], vehicle.inertia_wet, vehicle.inertia_dry, vehicle.mass_wet, vehicle.mass_dry)
print(f"Inertia: {I_B}")

# Angular acceleration
omega_B = state[IDX_OMEGA]
I_omega = I_B * omega_B
omega_cross_Iomega = np.cross(omega_B, I_omega)
omega_dot_B = (M_total_B - omega_cross_Iomega) / I_B
print(f"omega_dot_B: {omega_dot_B}")

# Check if thrust_vec_B is really [T, 0, 0]
print(f"\nGimbal at t=0: {ref_point_0.gimbal}")
print(f"Thrust vec body from trajectory: {ref_point_0.thrust_vec_B()}")