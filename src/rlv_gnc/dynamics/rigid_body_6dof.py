"""
6-DOF Rigid Body Dynamics for RLV

State vector (13 elements):
    x = [r_I (3), v_I (3), q_I←B (4), ω_B (3)]
    r_I: position in inertial frame (UEN) [m]
    v_I: velocity in inertial frame [m/s]
    q_I←B: quaternion (scalar-first, Hamilton) rotating body to inertial
    ω_B: angular velocity in body frame [rad/s]

Control vector (4 elements):
    u = [thrust_cmd, gimbal_cmd_x, gimbal_cmd_y, gimbal_cmd_z]
    thrust_cmd: normalized throttle [0, 1]
    gimbal_cmd: commanded gimbal angles [rad] (x, y, z) - z typically unused

Frame Conventions:
- Inertial frame I (UEN): x Up, y East, z North — landing-site-fixed, flat Earth
- Body frame B: x_B along vehicle longitudinal axis (nose forward), engine at r_T,B = [-ℓ_T, 0, 0]^T
- Quaternion: Hamilton convention, scalar-first q = [q0, qv], q_{I←B} (rotates vector from B to I)
  - DCM: C_{I/B}(q) = (q0² - qv·qv)I + 2 qv qv^T + 2 q0 [qv×]
  - v_I = C_{I/B}(q) v_B  (rotate body vector to inertial)
  - q ⊗ p = [q0 p0 - qv·pv, q0 pv + p0 qv + qv × pv] (applies p then q)
"""

import numpy as np

try:
    import numba as nb
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def wrapper(func):
            return func
        return wrapper
    nb = type("nb", (), {"njit": njit})()

from ..core.config import EnvironmentConfig, VehicleConfig
from ..core.quaternion import (
    quat_normalize,
    quat_to_dcm,
)

# State indices for readability (14 states with mass)
IDX_POS = slice(0, 3)      # r_I
IDX_VEL = slice(3, 6)      # v_I
IDX_QUAT = slice(6, 10)    # q_I←B
IDX_OMEGA = slice(10, 13)  # ω_B
IDX_MASS = 13              # mass [kg]

# Control indices
IDX_THRUST = 0
IDX_GIMBAL_X = 1
IDX_GIMBAL_Y = 2
IDX_GIMBAL_Z = 3


@nb.njit(cache=True, fastmath=False)
def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix [v×] for 3-vector."""
    out = np.empty((3, 3))
    out[0, 0] = 0.0
    out[0, 1] = -v[2]
    out[0, 2] = v[1]
    out[1, 0] = v[2]
    out[1, 1] = 0.0
    out[1, 2] = -v[0]
    out[2, 0] = -v[1]
    out[2, 1] = v[0]
    out[2, 2] = 0.0
    return out


@nb.njit(cache=True, fastmath=False)
def cross_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product a × b."""
    out = np.empty(3)
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]
    return out


@nb.njit(cache=True, fastmath=False)
def compute_mass(t: float, mass_wet: float, mass_dry: float, mdot: float) -> float:
    """Compute current mass based on fuel consumption."""
    m = mass_wet - mdot * t
    return max(m, mass_dry)


@nb.njit(cache=True, fastmath=False)
def compute_inertia(mass: float, mass_wet: float, mass_dry: float,
                    inertia_wet: np.ndarray, inertia_dry: np.ndarray) -> np.ndarray:
    """Interpolate inertia tensor between wet and dry based on mass fraction."""
    if mass_wet <= mass_dry:
        return inertia_dry
    alpha = (mass - mass_dry) / (mass_wet - mass_dry)
    alpha = max(0.0, min(1.0, alpha))
    out = np.empty(3)
    out[0] = alpha * inertia_wet[0] + (1 - alpha) * inertia_dry[0]
    out[1] = alpha * inertia_wet[1] + (1 - alpha) * inertia_dry[1]
    out[2] = alpha * inertia_wet[2] + (1 - alpha) * inertia_dry[2]
    return out


def rigid_body_ode(state: np.ndarray, control: np.ndarray,
                    t: float,
                    vehicle: VehicleConfig,
                    env: EnvironmentConfig,
                    atmosphere_rho: float,
                    wind_vel: np.ndarray,
                    thrust_actual: float,
                    gimbal_actual: np.ndarray) -> np.ndarray:
    """
    6-DOF ODE: dx/dt = f(x, u, t)

    Args:
        state: [r_I(3), v_I(3), q_I←B(4), ω_B(3), mass(1)] - 14 states
        control: [thrust_cmd, gimbal_cmd_x, gimbal_cmd_y, gimbal_cmd_z]
        t: current time [s]
        vehicle: VehicleConfig
        env: EnvironmentConfig
        atmosphere_rho: current atmospheric density [kg/m³]
        wind_vel: wind velocity in inertial frame [m/s]
        thrust_actual: actual thrust from actuator model [N]
        gimbal_actual: actual gimbal angles from actuator model [rad]

    Returns:
        xdot: [v_I(3), a_I(3), qdot(4), ωdot_B(3), mdot(1)] - 14 states
    """
    # Extract state
    _r_I = state[IDX_POS]
    v_I = state[IDX_VEL]
    q = state[IDX_QUAT]
    omega_B = state[IDX_OMEGA]
    mass = state[IDX_MASS]

    # Normalize quaternion (numerical safety)
    q = quat_normalize(q)

    # DCM: body to inertial
    C_IB = quat_to_dcm(q)

    # Current mass and inertia
    # Mass flow rate from thrust and Isp: mdot = thrust / (Isp * g0)
    g0 = 9.80665
    mdot = thrust_actual / (vehicle.Isp * g0) if thrust_actual > 0 else 0.0
    I_B = compute_inertia(mass, vehicle.mass_wet, vehicle.mass_dry,
                          np.array(vehicle.inertia_wet), np.array(vehicle.inertia_dry))

    # ============================================================
    # FORCES
    # ============================================================

    # Thrust in body frame (along +x_B axis, engine at negative x pushes vehicle forward)
    # Gimbal rotates thrust vector: small angle approximation
    # Thrust direction in body frame: [cos(δy)cos(δx), sin(δx), sin(δy)cos(δx)] ≈ [1, δx, δy]
    thrust_vec_B = np.array([
        thrust_actual,
        thrust_actual * gimbal_actual[0],  # δx (pitch)
        thrust_actual * gimbal_actual[1],  # δy (yaw)
    ])

    # Rotate thrust to inertial frame
    thrust_I = C_IB @ thrust_vec_B

    # Gravity (UEN: x is Up, so gravity is -x direction)
    gravity_I = np.array([-mass * env.g, 0.0, 0.0])

    # Aerodynamic drag
    # Relative velocity: v_rel = v_I - wind_I
    v_rel_I = v_I - wind_vel
    v_rel_mag = np.sqrt(v_rel_I[0]**2 + v_rel_I[1]**2 + v_rel_I[2]**2)

    if v_rel_mag > 1e-6:
        # Drag direction opposite to relative velocity
        drag_dir_I = -v_rel_I / v_rel_mag
        # Dynamic pressure
        q_dyn = 0.5 * atmosphere_rho * v_rel_mag**2
        # Drag force in inertial frame (simplified: use body-axis drag coefficients transformed)
        # For simplicity, use axial drag coefficient
        drag_mag = q_dyn * vehicle.S_ref * vehicle.C_A[0]
        drag_I = drag_mag * drag_dir_I
    else:
        drag_I = np.zeros(3)

    # Total force in inertial frame
    F_total_I = thrust_I + gravity_I + drag_I

    # Acceleration in inertial frame
    a_I = F_total_I / mass

    # ============================================================
    # MOMENTS
    # ============================================================

    # Thrust offset moment (engine at engine_offset in body frame)
    r_T_B = np.array(vehicle.engine_offset)
    M_thrust_B = cross_product(r_T_B, thrust_vec_B)

    # Aerodynamic moment (center of pressure offset)
    r_CP_B = np.array(vehicle.cp_offset)
    # Drag force in body frame
    drag_B = C_IB.T @ drag_I
    M_aero_B = cross_product(r_CP_B, drag_B)

    # Total moment in body frame
    M_total_B = M_thrust_B + M_aero_B

    # Angular acceleration: I * ωdot + ω × (I * ω) = M
    # ωdot = I⁻¹ * (M - ω × (I * ω))
    I_omega = np.array([I_B[0] * omega_B[0], I_B[1] * omega_B[1], I_B[2] * omega_B[2]])
    omega_cross_Iomega = cross_product(omega_B, I_omega)
    omega_dot_B = (M_total_B - omega_cross_Iomega) / I_B

    # ============================================================
    # QUATERNION KINEMATICS
    # ============================================================
    # dq/dt = 0.5 * Ω(ω) * q
    # Ω(ω) = [[0, -ωx, -ωy, -ωz],
    #         [ωx, 0, ωz, -ωy],
    #         [ωy, -ωz, 0, ωx],
    #         [ωz, ωy, -ωx, 0]]
    wx, wy, wz = omega_B[0], omega_B[1], omega_B[2]
    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]

    qdot = np.empty(4)
    qdot[0] = 0.5 * (-wx * q1 - wy * q2 - wz * q3)
    qdot[1] = 0.5 * (wx * q0 + wz * q2 - wy * q3)
    qdot[2] = 0.5 * (wy * q0 - wz * q1 + wx * q3)
    qdot[3] = 0.5 * (wz * q0 + wy * q1 - wx * q2)

    # ============================================================
    # ASSEMBLE STATE DERIVATIVE (14 states with mass)
    # ============================================================
    xdot = np.empty(14)
    xdot[IDX_POS] = v_I
    xdot[IDX_VEL] = a_I
    xdot[IDX_QUAT] = qdot
    xdot[IDX_OMEGA] = omega_dot_B
    xdot[IDX_MASS] = -mdot  # Mass derivative (negative for mass loss)

    return xdot


# Numba-compatible ODE with packed parameters (for production use)
@nb.njit(cache=True, fastmath=False)
def rigid_body_ode_numba(state: np.ndarray, control: np.ndarray,
                          t: float,
                          vehicle_data: tuple,
                          env_data: tuple,
                          atmosphere_rho: float,
                          wind_vel: np.ndarray,
                          thrust_actual: float,
                          gimbal_actual: np.ndarray) -> np.ndarray:
    """
    Numba-compatible 6-DOF ODE with packed parameters.

    vehicle_data: (mass_wet, mass_dry, Isp, thrust_max, thrust_min,
                   engine_offset[3], inertia_wet[3], inertia_dry[3],
                   S_ref, C_A[3], cp_offset[3])
    env_data: (g,)
    """
    # Unpack vehicle data
    mass_wet = vehicle_data[0]
    mass_dry = vehicle_data[1]
    Isp = vehicle_data[2]
    _ = vehicle_data[3]  # thrust_max (unused)
    _ = vehicle_data[4]  # thrust_min (unused)
    engine_offset = vehicle_data[5]
    inertia_wet = vehicle_data[6]
    inertia_dry = vehicle_data[7]
    S_ref = vehicle_data[8]
    C_A = vehicle_data[9]
    cp_offset = vehicle_data[10]

    # Unpack env data
    g = env_data[0]

    g0 = 9.80665

    # Extract state (14 states: r_I[3], v_I[3], q[4], omega_B[3], mass[1])
    _ = state[0:3]
    v_I = state[3:6]
    q = state[6:10]
    omega_B = state[10:13]
    mass = state[13]

    # Normalize quaternion
    q_norm = np.sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])
    q0 = q[0] / q_norm
    q1 = q[1] / q_norm
    q2 = q[2] / q_norm
    q3 = q[3] / q_norm

    # DCM: body to inertial (inline for numba)
    # C = (q0² - qv·qv)I + 2 qv qv^T + 2 q0 [qv×]
    qv_dot_qv = q1*q1 + q2*q2 + q3*q3
    s = q0*q0 - qv_dot_qv

    C_IB = np.empty((3, 3))
    C_IB[0, 0] = s + 2*q1*q1
    C_IB[0, 1] = 2*(q1*q2 - q0*q3)
    C_IB[0, 2] = 2*(q1*q3 + q0*q2)
    C_IB[1, 0] = 2*(q1*q2 + q0*q3)
    C_IB[1, 1] = s + 2*q2*q2
    C_IB[1, 2] = 2*(q2*q3 - q0*q1)
    C_IB[2, 0] = 2*(q1*q3 - q0*q2)
    C_IB[2, 1] = 2*(q2*q3 + q0*q1)
    C_IB[2, 2] = s + 2*q3*q3

    # Mass flow rate from thrust
    mdot = thrust_actual / (Isp * g0) if thrust_actual > 0 else 0.0
    if mass < mass_dry:
        mass = mass_dry
        mdot = 0.0

    # Interpolate inertia based on current mass
    if mass_wet > mass_dry:
        alpha = (mass - mass_dry) / (mass_wet - mass_dry)
        if alpha < 0:
            alpha = 0.0
        if alpha > 1:
            alpha = 1.0
        I_B0 = alpha * inertia_wet[0] + (1 - alpha) * inertia_dry[0]
        I_B1 = alpha * inertia_wet[1] + (1 - alpha) * inertia_dry[1]
        I_B2 = alpha * inertia_wet[2] + (1 - alpha) * inertia_dry[2]
    else:
        I_B0 = inertia_dry[0]
        I_B1 = inertia_dry[1]
        I_B2 = inertia_dry[2]

    I_B = np.array([I_B0, I_B1, I_B2])

    # ============================================================
    # FORCES
    # ============================================================

    # Thrust in body frame (along +x_B axis, engine at negative x pushes vehicle forward)
    thrust_vec_B = np.array([
        thrust_actual,
        thrust_actual * gimbal_actual[0],
        thrust_actual * gimbal_actual[1],
    ])

    # Rotate thrust to inertial frame
    thrust_I0 = C_IB[0,0]*thrust_vec_B[0] + C_IB[0,1]*thrust_vec_B[1] + C_IB[0,2]*thrust_vec_B[2]
    thrust_I1 = C_IB[1,0]*thrust_vec_B[0] + C_IB[1,1]*thrust_vec_B[1] + C_IB[1,2]*thrust_vec_B[2]
    thrust_I2 = C_IB[2,0]*thrust_vec_B[0] + C_IB[2,1]*thrust_vec_B[1] + C_IB[2,2]*thrust_vec_B[2]
    thrust_I = np.array([thrust_I0, thrust_I1, thrust_I2])

    # Gravity (UEN: x is Up, so gravity is -x direction)
    gravity_I = np.array([-mass * g, 0.0, 0.0])

    # Aerodynamic drag
    v_rel_I = v_I - wind_vel
    v_rel_mag = np.sqrt(v_rel_I[0]**2 + v_rel_I[1]**2 + v_rel_I[2]**2)

    if v_rel_mag > 1e-6:
        drag_dir_I0 = -v_rel_I[0] / v_rel_mag
        drag_dir_I1 = -v_rel_I[1] / v_rel_mag
        drag_dir_I2 = -v_rel_I[2] / v_rel_mag
        q_dyn = 0.5 * atmosphere_rho * v_rel_mag**2
        drag_mag = q_dyn * S_ref * C_A[0]
        drag_I = np.array([drag_mag * drag_dir_I0, drag_mag * drag_dir_I1, drag_mag * drag_dir_I2])
    else:
        drag_I = np.zeros(3)

    # Total force
    F_total_I = thrust_I + gravity_I + drag_I
    a_I = F_total_I / mass

    # ============================================================
    # MOMENTS
    # ============================================================

    # Thrust offset moment
    r_T_B = engine_offset
    M_thrust_B0 = r_T_B[1]*thrust_vec_B[2] - r_T_B[2]*thrust_vec_B[1]
    M_thrust_B1 = r_T_B[2]*thrust_vec_B[0] - r_T_B[0]*thrust_vec_B[2]
    M_thrust_B2 = r_T_B[0]*thrust_vec_B[1] - r_T_B[1]*thrust_vec_B[0]
    M_thrust_B = np.array([M_thrust_B0, M_thrust_B1, M_thrust_B2])

    # Aerodynamic moment
    # Drag in body frame: drag_B = C_IB.T @ drag_I
    drag_B0 = C_IB[0,0]*drag_I[0] + C_IB[1,0]*drag_I[1] + C_IB[2,0]*drag_I[2]
    drag_B1 = C_IB[0,1]*drag_I[0] + C_IB[1,1]*drag_I[1] + C_IB[2,1]*drag_I[2]
    drag_B2 = C_IB[0,2]*drag_I[0] + C_IB[1,2]*drag_I[1] + C_IB[2,2]*drag_I[2]
    drag_B = np.array([drag_B0, drag_B1, drag_B2])

    r_CP_B = cp_offset
    M_aero_B0 = r_CP_B[1]*drag_B[2] - r_CP_B[2]*drag_B[1]
    M_aero_B1 = r_CP_B[2]*drag_B[0] - r_CP_B[0]*drag_B[2]
    M_aero_B2 = r_CP_B[0]*drag_B[1] - r_CP_B[1]*drag_B[0]
    M_aero_B = np.array([M_aero_B0, M_aero_B1, M_aero_B2])

    # Total moment
    M_total_B = M_thrust_B + M_aero_B

    # Angular acceleration
    I_omega0 = I_B[0] * omega_B[0]
    I_omega1 = I_B[1] * omega_B[1]
    I_omega2 = I_B[2] * omega_B[2]

    omega_cross_Iomega0 = omega_B[1]*I_omega2 - omega_B[2]*I_omega1
    omega_cross_Iomega1 = omega_B[2]*I_omega0 - omega_B[0]*I_omega2
    omega_cross_Iomega2 = omega_B[0]*I_omega1 - omega_B[1]*I_omega0
    omega_cross_Iomega = np.array([omega_cross_Iomega0, omega_cross_Iomega1, omega_cross_Iomega2])

    omega_dot_B = (M_total_B - omega_cross_Iomega) / I_B

    # ============================================================
    # QUATERNION KINEMATICS
    # ============================================================
    wx, wy, wz = omega_B[0], omega_B[1], omega_B[2]

    qdot0 = 0.5 * (-wx * q1 - wy * q2 - wz * q3)
    qdot1 = 0.5 * (wx * q0 + wz * q2 - wy * q3)
    qdot2 = 0.5 * (wy * q0 - wz * q1 + wx * q3)
    qdot3 = 0.5 * (wz * q0 + wy * q1 - wx * q2)
    qdot = np.array([qdot0, qdot1, qdot2, qdot3])

    # ============================================================
    # ASSEMBLE STATE DERIVATIVE (14 states with mass)
    # ============================================================
    xdot = np.empty(14)
    xdot[0:3] = v_I
    xdot[3:6] = a_I
    xdot[6:10] = qdot
    xdot[10:13] = omega_dot_B
    xdot[13] = -mdot  # Mass derivative (negative for mass loss)

    return xdot


# Non-Numba wrapper for generic RK4 integration
def rigid_body_ode_generic(state: np.ndarray, control: np.ndarray,
                           t: float, vehicle: VehicleConfig, env: EnvironmentConfig,
                           atmosphere_rho: float, wind_vel: np.ndarray,
                           thrust_actual: float, gimbal_actual: np.ndarray) -> np.ndarray:
    """Non-Numba wrapper for generic RK4 integrator."""
    return rigid_body_ode(
        state, control, t, vehicle, env, atmosphere_rho, wind_vel, thrust_actual, gimbal_actual
    )


class State6DOF:
    """Named access to 6-DOF state vector (14 states with mass)."""

    def __init__(self, state: np.ndarray):
        self._state = state

    @property
    def pos(self) -> np.ndarray:
        return self._state[IDX_POS].copy()

    @property
    def vel(self) -> np.ndarray:
        return self._state[IDX_VEL].copy()

    @property
    def quat(self) -> np.ndarray:
        return self._state[IDX_QUAT].copy()

    @property
    def omega(self) -> np.ndarray:
        return self._state[IDX_OMEGA].copy()

    @property
    def mass(self) -> float:
        return float(self._state[IDX_MASS])

    @property
    def r_I(self) -> np.ndarray:
        return self.pos

    @property
    def v_I(self) -> np.ndarray:
        return self.vel

    @property
    def q_IB(self) -> np.ndarray:
        return self.quat

    @property
    def omega_B(self) -> np.ndarray:
        return self.omega

    def altitude(self) -> float:
        """Altitude (UEN: x is up)."""
        return self._state[0]

    def downrange(self) -> float:
        """Downrange distance (UEN: z is north)."""
        return np.sqrt(self._state[1]**2 + self._state[2]**2)

    def speed(self) -> float:
        return np.linalg.norm(self.vel)

    def tilt_angle_deg(self) -> float:
        """Vehicle tilt from vertical (degrees)."""
        q = self.quat
        # Body x-axis in inertial frame
        C_IB = quat_to_dcm(q)
        x_body_I = C_IB[:, 0]
        # Angle from vertical (inertial x-axis)
        cos_tilt = x_body_I[0]  # dot with [1, 0, 0]
        cos_tilt = np.clip(cos_tilt, -1.0, 1.0)
        return np.degrees(np.arccos(cos_tilt))

    def __array__(self):
        return self._state

    def __len__(self):
        return 14

    def __getitem__(self, key):
        return self._state[key]

    def copy(self):
        return State6DOF(self._state.copy())


def make_initial_state(altitude: float = 1000.0,
                       downrange: float = 1000.0,
                       velocity: tuple = (-50.0, 0.0, -10.0),
                       attitude_deg: tuple = (0.0, 0.0, 0.0),
                       omega: tuple = (0.0, 0.0, 0.0),
                       mass: float = None) -> np.ndarray:
    """Create initial state vector for 6-DOF simulation (14 states with mass).

    UEN frame: x=Up, y=East (crossrange), z=North (downrange).
    Downrange is along +z (North) in UEN frame.
    """
    from ..core.quaternion import quat_exp

    # Position (UEN: x=up, y=east, z=north)
    # Downrange is along +z (North)
    r_I = np.array([altitude, 0.0, downrange])

    # Velocity
    v_I = np.array(velocity)

    # Attitude from Euler angles (roll, pitch, yaw) -> quaternion
    # Small angle: q ≈ [1, φ/2, θ/2, ψ/2]
    roll, pitch, yaw = np.radians(attitude_deg)
    # Using exponential map for finite angles
    euler_vec = np.array([roll, pitch, yaw])
    q = quat_exp(euler_vec)

    # Angular velocity
    omega_B = np.array(omega)

    state = np.empty(14)
    state[IDX_POS] = r_I
    state[IDX_VEL] = v_I
    state[IDX_QUAT] = q
    state[IDX_OMEGA] = omega_B
    state[IDX_MASS] = mass if mass is not None else 20000.0  # Default wet mass

    return state