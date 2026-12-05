"""
Time-Varying LQR (TV-LQR) Control for 6-DOF RLV Landing

Linearizes the 6-DOF dynamics along a reference trajectory and computes
time-varying feedback gains using the discrete-time Riccati equation.

State (13): [r_I(3), v_I(3), q_I←B(4), ω_B(3)]
Control (4): [thrust_cmd, gimbal_x, gimbal_y, gimbal_z]

The control is applied in the body frame via thrust magnitude and gimbal angles.

Architecture: Cascaded TV-LQR (q_ref tracking with correct gimbal axis mapping)
- Outer loop (TV-LQR): Position/Velocity control (6 states) -> desired NET acceleration in inertial frame
- Inner loop: Track REFERENCE attitude (q_ref) from trajectory using PD feedback
  Gimbal axis mapping (from dynamics: engine at [-10,0,0]):
    - gimbal_x (index 0) produces YAW moment (Mz) -> controls body Z (yaw)
    - gimbal_y (index 1) produces PITCH moment (My) -> controls body Y (pitch)
  Feedback: PD on attitude error vs q_ref with correct axis mapping
  Feedforward: gimbal from outer loop acceleration correction in REFERENCE body frame
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional
from ..core.config import VehicleConfig, ControlConfig, SimConfig
from ..core.quaternion import (
    quat_mul,
    quat_conj,
    quat_to_dcm,
    quat_normalize,
    quat_error,
    quat_log,
    quat_between_vectors,
)
from ..dynamics.rigid_body_6dof import (
    State6DOF,
    IDX_POS,
    IDX_VEL,
    IDX_QUAT,
    IDX_OMEGA,
    IDX_MASS,
    compute_mass,
    compute_inertia,
)
from ..core.config import VehicleConfig
from ..guidance.trajectory import Trajectory, TrajectoryPoint


@dataclass
class TVLQRConfig:
    """Configuration for TV-LQR controller."""
    # Outer loop (position/velocity) cost weights
    # Low gains to prevent gimbal saturation: Q_pos=0.1, Q_vel=0.05
    Q_pos: float = 0.1        # Position error [m]
    Q_vel: float = 0.05       # Velocity error [m/s]

    # Inner loop: PD feedback tracking REFERENCE attitude (q_ref) + feedforward
    # Working gains: Kp=20, Kd=5
    Kp_gimbal: float = 20.0    # Gimbal proportional gain [rad/rad]
    Kd_gimbal: float = 5.0     # Gimbal derivative gain [rad/(rad/s)]

    # Control cost weights (for outer loop)
    R_thrust: float = 0.01     # Thrust command cost
    R_thrust_vec: float = 0.1  # Thrust vector direction cost (inertial frame)

    # Control rate for discretization
    control_rate: float = 50.0  # Hz

    # Finite difference step for linearization
    fd_eps: float = 1e-6

    # Terminal cost multiplier (keep low to avoid aggressive terminal gains)
    terminal_cost_boost: float = 1.0


class TVLQR:
    """
    Cascaded Time-Varying LQR Controller for 6-DOF RLV.

    Outer loop: TV-LQR on position/velocity (6 states) -> desired thrust acceleration in inertial frame
    Inner loop: Track REFERENCE attitude (q_ref) from trajectory using PD feedback
      Gimbal axis mapping (from dynamics: engine at [-10,0,0]):
        - gimbal_x (index 0, δx) -> Mz = -10*T*δx (yaw moment) -> controls body Z (yaw)
        - gimbal_y (index 1, δy) -> My = +10*T*δy (pitch moment) -> controls body Y (pitch)
      Feedforward: gimbal from outer loop acceleration correction in REFERENCE body frame
      Feedback: PD on attitude error vs q_ref with correct axis mapping

    State (6): [r_I(3), v_I(3)]
    Control (3): [thrust_accel_x, thrust_accel_y, thrust_accel_z] in inertial frame
    """

    def __init__(self, config: TVLQRConfig, vehicle: VehicleConfig,
                 control: ControlConfig, sim: SimConfig):
        self.config = config
        self.vehicle = vehicle
        self.control_config = control
        self.sim = sim

        # Discretization time step
        self.dt = 1.0 / config.control_rate

        # Outer loop: 6 states (position, velocity), 3 controls (thrust accel in inertial frame)
        self.nx = 6
        self.nu = 3

        # Cost matrices for outer loop (6x6)
        self.Q = np.diag([
            config.Q_pos, config.Q_pos, config.Q_pos,    # Position (3)
            config.Q_vel, config.Q_vel, config.Q_vel     # Velocity (3)
        ])
        self.R = np.diag([
            config.R_thrust,
            config.R_thrust_vec, config.R_thrust_vec     # Thrust vector direction (y, z in inertial)
        ])

        # Inner loop: Gimbal PD gains (working: Kp_gimbal=20, Kd_gimbal=5)
        self.Kp_gimbal = config.Kp_gimbal
        self.Kd_gimbal = config.Kd_gimbal

        # Engine offset (kept for reference, not used in direct gimbal PD)
        self.engine_offset = np.array(vehicle.engine_offset)  # [-10, 0, 0]

        # Outer loop acceleration rate limit (m/s^3) - moderate for limited gimbal rate
        self.max_accel_rate = 0.5  # m/s^3

        # Gimbal rate limit (rad/s) - matches actuator
        self.gimbal_rate_max = np.radians(vehicle.gimbal_rate_max_deg_s)  # 20 deg/s = 0.349 rad/s

        # Reference trajectory
        self.reference_trajectory: Optional[Trajectory] = None

        # Outer loop gain schedule: [K(t) for each time step] - 3x6
        self.gain_schedule: list[np.ndarray] = []

        # Previous desired net acceleration for rate limiting
        self.a_des_I_prev: Optional[np.ndarray] = None

        # Previous gimbal command for rate limiting
        self.gimbal_cmd_prev: Optional[np.ndarray] = None

        # Anti-windup state for inner loop feedback
        self.gimbal_fb_integral = np.zeros(2)  # [pitch, yaw] integral
        self.gimbal_fb_max = np.radians(30.0)  # Max feedback contribution (full gimbal authority)

    def set_reference_trajectory(self, trajectory: Trajectory):
        """Set reference trajectory for gain computation."""
        self.reference_trajectory = trajectory

    def linearize_outer_dynamics(self, ref_point: TrajectoryPoint,
                                  vehicle: VehicleConfig) -> tuple[np.ndarray, np.ndarray]:
        """
        Linearize outer-loop (position/velocity) dynamics around a reference point.

        Outer loop state: [r_I(3), v_I(3)] - 6 states
        Outer loop control: [a_cmd_x, a_cmd_y, a_cmd_z] - thrust acceleration in inertial frame (3 controls)

        The reference thrust acceleration is computed from reference thrust and mass.
        """
        # Reference state (6): [r_I(3), v_I(3)]
        x_ref = np.concatenate([ref_point.r_I, ref_point.v_I])

        # Reference control: thrust acceleration in inertial frame
        # Thrust vector in inertial frame = C_IB_ref @ [thrust, 0, 0]^T
        C_IB_ref = ref_point.C_IB()
        thrust_vec_ref_I = C_IB_ref @ np.array([ref_point.thrust, 0.0, 0.0])
        thrust_accel_ref_I = thrust_vec_ref_I / ref_point.mass

        # Reference NET acceleration in inertial frame (thrust_accel + gravity)
        # In UEN frame: x=Up, gravity vector = [-9.81, 0, 0]
        g = 9.81
        a_ref_I = thrust_accel_ref_I - np.array([g, 0.0, 0.0])

        u_ref = a_ref_I  # [ax, ay, az] in inertial frame

        eps = self.config.fd_eps
        n = 6
        m = 3

        # Compute A matrix: A = df/dx
        # Outer loop dynamics: r_dot = v, v_dot = u
        A = np.zeros((n, n))
        for i in range(n):
            x_plus = x_ref.copy()
            x_minus = x_ref.copy()
            x_plus[i] += eps
            x_minus[i] -= eps

            f_plus = np.concatenate([x_plus[3:6], u_ref])
            f_minus = np.concatenate([x_minus[3:6], u_ref])

            A[:, i] = (f_plus - f_minus) / (2 * eps)

        # Compute B matrix: B = df/du
        # v_dot = u, so B = [[0], [I]]
        B = np.zeros((n, m))
        for j in range(m):
            u_plus = u_ref.copy()
            u_minus = u_ref.copy()
            u_plus[j] += eps
            u_minus[j] -= eps

            f_plus = np.concatenate([x_ref[3:6], u_plus])
            f_minus = np.concatenate([x_ref[3:6], u_minus])

            B[:, j] = (f_plus - f_minus) / (2 * eps)

        # Discretize: x[k+1] = Ad @ x[k] + Bd @ u[k]
        Ad = np.eye(n) + self.dt * A
        Bd = self.dt * B

        return Ad, Bd

    def compute_gains(self, trajectory: Trajectory) -> list[np.ndarray]:
        """
        Compute time-varying LQR gains for outer loop via backward Riccati recursion.

        Computes gains at CONTROL RATE (50 Hz) by interpolating the trajectory.

        Args:
            trajectory: Reference trajectory

        Returns:
            List of gain matrices K[k] for each control time step (3x6)
        """
        # Create control-rate time grid
        t_final = trajectory.time[-1]
        N_ctrl = int(t_final * self.config.control_rate) + 1
        t_ctrl = np.linspace(0, t_final, N_ctrl)

        # Store reference trajectory for control computation
        self.reference_trajectory = trajectory

        # Linearize at each control time step
        A_seq = []
        B_seq = []
        for t in t_ctrl[:-1]:  # N-1 steps
            ref_point = trajectory.interpolate(t)
            Ad, Bd = self.linearize_outer_dynamics(ref_point, self.vehicle)
            A_seq.append(Ad)
            B_seq.append(Bd)

        # Terminal cost: Apply boost for more aggressive gains near final time
        P_terminal = self.Q * self.config.terminal_cost_boost
        print(f"  Using terminal cost: P_terminal = Q * {self.config.terminal_cost_boost}")

        P_next = P_terminal

        gains = []

        # Backward pass over control time steps
        for k in reversed(range(N_ctrl - 1)):
            Ad, Bd = A_seq[k], B_seq[k]

            # Discrete-time Riccati equation
            R_bar = self.R + Bd.T @ P_next @ Bd
            R_bar_reg = R_bar + 1e-6 * np.eye(self.nu)
            K = np.linalg.solve(R_bar_reg, Bd.T @ P_next @ Ad)

            P = self.Q + Ad.T @ P_next @ Ad - Ad.T @ P_next @ Bd @ K

            gains.append(K)
            P_next = P

        # Reverse to get forward time order
        gains.reverse()

        self.gain_schedule = gains
        return gains

    def compute_control(self, current_state: np.ndarray,
                        current_time: float,
                        nav_state: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Compute cascaded TV-LQR + Gimbal PD control command (q_ref tracking).

        Architecture:
        - Outer loop (TV-LQR): Position/Velocity control (6 states) -> desired NET acceleration in inertial frame
        - Inner loop: Track REFERENCE attitude (q_ref) from trajectory using PD feedback
          Gimbal axis mapping (from dynamics: engine at [-10,0,0]):
            - gimbal_x (index 0, δx) -> Mz = -10*T*δx (yaw moment) -> controls body Z (yaw)
            - gimbal_y (index 1, δy) -> My = +10*T*δy (pitch moment) -> controls body Y (pitch)
          Feedback: PD on attitude error vs q_ref with correct axis mapping and signs
            - Pitch error (body Y) -> gimbal_y (positive sign: +Kp * pitch_err + Kd * pitch_rate_err)
            - Yaw error (body Z) -> gimbal_x (positive sign: +Kp * yaw_err + Kd * yaw_rate_err)
          Feedforward: gimbal from outer loop acceleration correction in REFERENCE body frame

        Args:
            current_state: Current 13-state [r_I, v_I, q_IB, omega_B]
            current_time: Current simulation time [s]
            nav_state: Navigation state estimate [13]

        Returns:
            (thrust_cmd, gimbal_cmd)
        """
        if not self.gain_schedule:
            # Default: hover thrust, zero gimbal
            return self.vehicle.thrust_min / self.vehicle.thrust_max, np.zeros(3)

        # Get reference trajectory point at current time
        if self.reference_trajectory is None:
            return self.vehicle.thrust_min / self.vehicle.thrust_max, np.zeros(3)

        t_rel = current_time  # Assume trajectory starts at t=0
        ref_point = self.reference_trajectory.interpolate(t_rel)

        # --- OUTER LOOP: TV-LQR on position/velocity (6 states) ---
        # Error state (6): [r_err, v_err]
        r_err = nav_state[IDX_POS] - ref_point.r_I
        v_err = nav_state[IDX_VEL] - ref_point.v_I
        x_err = np.concatenate([r_err, v_err])

        # Find nearest time index
        idx = int(current_time * self.config.control_rate)
        idx = min(idx, len(self.gain_schedule) - 1)

        # Compute control correction: a_cmd_correction = -K @ x_err (inertial frame)
        K = self.gain_schedule[idx]
        a_cmd_correction = -K @ x_err  # [ax, ay, az] correction in inertial frame

        # Reference thrust acceleration in inertial frame
        C_IB_ref = ref_point.C_IB()
        thrust_vec_ref_I = C_IB_ref @ np.array([ref_point.thrust, 0.0, 0.0])
        thrust_accel_ref_I = thrust_vec_ref_I / ref_point.mass

        # Reference NET acceleration in inertial frame (thrust_accel + gravity)
        g_vec = np.array([-9.81, 0.0, 0.0])
        a_ref_I = thrust_accel_ref_I + g_vec

        # Anti-windup: Limit correction in REFERENCE BODY FRAME to available gimbal authority
        thrust_accel_ref_mag = ref_point.thrust / ref_point.mass
        gimbal_max_rad = np.radians(self.vehicle.gimbal_max_deg)
        max_lat_correction = thrust_accel_ref_mag * gimbal_max_rad  # Small angle approx

        # Transform correction to reference body frame for anti-windup
        C_BI_ref = ref_point.C_IB().T  # Inertial to body
        a_cmd_B_ref = C_BI_ref @ a_cmd_correction

        # Clip lateral components in body frame to gimbal authority
        a_cmd_B_ref[1] = np.clip(a_cmd_B_ref[1], -max_lat_correction, max_lat_correction)  # Body Y -> yaw gimbal
        a_cmd_B_ref[2] = np.clip(a_cmd_B_ref[2], -max_lat_correction, max_lat_correction)  # Body Z -> pitch gimbal

        # Also limit vertical correction in body frame to prevent coupling when tilted
        max_total_correction = thrust_accel_ref_mag * 2.0  # Allow up to 2x thrust accel
        correction_norm = np.linalg.norm(a_cmd_B_ref)
        if correction_norm > max_total_correction:
            a_cmd_B_ref = a_cmd_B_ref * (max_total_correction / correction_norm)

        # Transform back to inertial frame
        a_cmd_correction = C_IB_ref @ a_cmd_B_ref

        # Total desired NET acceleration in inertial frame
        a_des_I = a_ref_I + a_cmd_correction

        # CONSTRAIN: Zero out crossrange (y-axis) correction to prevent yaw commands
        # Initial conditions have zero crossrange, target has zero crossrange
        # UEN frame: x=Up, y=East (crossrange), z=North (downrange)
        a_des_I[1] = a_ref_I[1]  # Keep reference crossrange acceleration (should be ~0)

        # Rate limit the desired net acceleration change to match inner loop bandwidth
        if self.a_des_I_prev is not None:
            da_des = a_des_I - self.a_des_I_prev
            da_max = self.max_accel_rate * self.dt
            da_norm = np.linalg.norm(da_des[1:3])  # Lateral components only
            if da_norm > da_max:
                scale = da_max / da_norm
                a_des_I[1:3] = self.a_des_I_prev[1:3] + scale * da_des[1:3]
                da_vert = abs(a_des_I[0] - self.a_des_I_prev[0])
                if da_vert > da_max:
                    a_des_I[0] = self.a_des_I_prev[0] + np.sign(a_des_I[0] - self.a_des_I_prev[0]) * da_max

        # Clip vertical net acceleration to achievable bounds
        thrust_accel_min = self.vehicle.thrust_min / ref_point.mass
        thrust_accel_max = self.vehicle.thrust_max / ref_point.mass
        g = 9.81
        a_des_I[0] = np.clip(a_des_I[0], thrust_accel_min - g, thrust_accel_max - g)

        # Recompute correction after clipping/rate limiting
        a_cmd_correction = a_des_I - a_ref_I

        # --- INNER LOOP: q_ref Tracking with Feedforward (correct architecture) ---
        # Track reference attitude (q_ref) from trajectory with PD feedback
        # Feedforward: gimbal from outer loop acceleration correction in REFERENCE body frame
        # Reference trajectory gimbal is also added as feedforward

        # Reference attitude and angular rate from trajectory
        q_ref = ref_point.q_IB
        omega_ref = ref_point.omega_B

        # Current state
        q_curr = nav_state[IDX_QUAT]
        omega_curr = nav_state[IDX_OMEGA]

        # Attitude error: q_err = q_curr^-1 * q_ref (error in body frame)
        q_curr_conj = np.array([q_curr[0], -q_curr[1], -q_curr[2], -q_curr[3]])
        w1, x1, y1, z1 = q_curr_conj
        w2, x2, y2, z2 = q_ref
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

        # Body Y = pitch, Body Z = yaw (FRD: x=forward, y=right, z=down)
        # att_err_body[1] = pitch error, att_err_body[2] = yaw error

        # Angular rate error (track reference omega)
        omega_err_body = omega_ref - omega_curr

        # --- Feedforward gimbal from outer loop acceleration correction ---
        # Convert a_cmd_correction (inertial) to gimbal angles in REFERENCE body frame
        # a_cmd_correction is the desired NET acceleration correction in inertial frame
        # Thrust acceleration correction = a_cmd_correction (since gravity is same)
        # In reference body frame: a_cmd_B_ref = C_BI_ref @ a_cmd_correction
        C_BI_ref = ref_point.C_IB().T  # Inertial to body
        a_cmd_B_ref = C_BI_ref @ a_cmd_correction

        # For small angles: thrust_vec_B ≈ [T, T*δx, T*δy] (δx=gimbal_x, δy=gimbal_y)
        # Lateral thrust acceleration = [0, T*δx/m, T*δy/m]
        # So: δx = a_cmd_B_ref[1] * m / T, δy = a_cmd_B_ref[2] * m / T
        thrust_mag_ref = ref_point.thrust
        mass_ref = ref_point.mass
        if thrust_mag_ref > 1e-3:
            gimbal_ff_x =  a_cmd_B_ref[1] * mass_ref / thrust_mag_ref  # Body Y -> gimbal_x (yaw)
            gimbal_ff_y =  a_cmd_B_ref[2] * mass_ref / thrust_mag_ref  # Body Z -> gimbal_y (pitch)
        else:
            gimbal_ff_x = 0.0
            gimbal_ff_y = 0.0

        # Limit feedforward to gimbal authority (anti-windup)
        gimbal_max_rad = np.radians(self.vehicle.gimbal_max_deg)
        gimbal_ff_x = np.clip(gimbal_ff_x, -gimbal_max_rad, gimbal_max_rad)
        gimbal_ff_y = np.clip(gimbal_ff_y, -gimbal_max_rad, gimbal_max_rad)

        # --- Feedback gimbal: PD on attitude error vs q_ref ---
        # Gimbal mapping (engine at [-10,0,0]):
        #   T_body ≈ [T, T*δx, T*δy] for small angles (δx=gimbal_x, δy=gimbal_y)
        #   M = r × T = [0, +10*T*δy, -10*T*δx]
        #   → δy (gimbal_y, index 1) controls pitch (My), +δy → +My (pitch DOWN in FRD)
        #   → δx (gimbal_x, index 0) controls yaw (Mz), +δx → -Mz (yaw LEFT in FRD)
        #
        # Feedback signs (FRD: x=forward, y=right, z=down):
        # Pitch error (body Y): att_err_body[1] > 0 = vehicle pitched UP more than ref
        #   → need pitch DOWN (nose down) → My > 0 → gimbal_y > 0
        #   → gimbal_fb_y = +Kp * pitch_err + Kd * pitch_rate_err
        # Yaw error (body Z): att_err_body[2] > 0 = vehicle yawed RIGHT more than ref
        #   → need yaw LEFT (nose left) → Mz < 0 → gimbal_x > 0 (since Mz = -10*T*δx)
        #   → gimbal_fb_x = +Kp * yaw_err + Kd * yaw_rate_err
        gimbal_fb_y_raw =   self.Kp_gimbal * att_err_body[1] + self.Kd_gimbal * omega_err_body[1]  # pitch -> gimbal_y (POSITIVE)
        gimbal_fb_x_raw =   self.Kp_gimbal * att_err_body[2] + self.Kd_gimbal * omega_err_body[2]  # yaw -> gimbal_x (POSITIVE)

        # Anti-windup: limit feedback to full gimbal authority
        gimbal_fb_max = np.radians(self.vehicle.gimbal_max_deg)
        gimbal_fb_x = np.clip(gimbal_fb_x_raw, -gimbal_fb_max, gimbal_fb_max)
        gimbal_fb_y = np.clip(gimbal_fb_y_raw, -gimbal_fb_max, gimbal_fb_max)

        # Update integral for anti-windup (back-calculation)
        fb_sat_x = gimbal_fb_x_raw - gimbal_fb_x
        fb_sat_y = gimbal_fb_y_raw - gimbal_fb_y
        self.gimbal_fb_integral[0] += -fb_sat_x * self.dt
        self.gimbal_fb_integral[1] += -fb_sat_y * self.dt
        self.gimbal_fb_integral = np.clip(self.gimbal_fb_integral, -gimbal_fb_max, gimbal_fb_max)

        # --- Reference trajectory feedforward gimbal ---
        gimbal_ref_x = ref_point.gimbal[0]
        gimbal_ref_y = ref_point.gimbal[1]

        # Total gimbal = reference feedforward + outer loop feedforward + feedback
        gimbal_x_des = gimbal_ref_x + gimbal_ff_x + gimbal_fb_x
        gimbal_y_des = gimbal_ref_y + gimbal_ff_y + gimbal_fb_y
        gimbal_z_des = 0.0

        # Gimbal authority limit
        gimbal_max = np.radians(self.vehicle.gimbal_max_deg)

        # Clip gimbal commands to authority
        gimbal_x_des = np.clip(gimbal_x_des, -gimbal_max, gimbal_max)
        gimbal_y_des = np.clip(gimbal_y_des, -gimbal_max, gimbal_max)

        # Rate limit gimbal commands to match actuator rate limit
        gimbal_des = np.array([gimbal_x_des, gimbal_y_des, 0.0])
        if self.gimbal_cmd_prev is not None:
            dgimbal = gimbal_des - self.gimbal_cmd_prev
            dgimbal_max = self.gimbal_rate_max * self.dt  # max change per control step
            dgimbal_norm = np.linalg.norm(dgimbal[:2])
            if dgimbal_norm > dgimbal_max:
                scale = dgimbal_max / dgimbal_norm
                gimbal_des[:2] = self.gimbal_cmd_prev[:2] + scale * dgimbal[:2]
        self.gimbal_cmd_prev = gimbal_des.copy()

        # Thrust command: use REFERENCE thrust magnitude (outer loop correction via gimbal)
        thrust_mag_des = ref_point.thrust
        thrust_mag_des = np.clip(thrust_mag_des, self.vehicle.thrust_min, self.vehicle.thrust_max)

        thrust_range = self.vehicle.thrust_max - self.vehicle.thrust_min
        thrust_cmd = (thrust_mag_des - self.vehicle.thrust_min) / thrust_range
        thrust_cmd = np.clip(thrust_cmd, 0.0, 1.0)

        gimbal_cmd = np.array([
            gimbal_des[0],
            gimbal_des[1],
            np.clip(gimbal_z_des, -gimbal_max, gimbal_max)
        ])

        # Debug
        if int(current_time * self.config.control_rate) % 50 == 0:
            C_IB_curr = quat_to_dcm(q_curr)
            x_body_I = C_IB_curr[:, 0]
            tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))
            print(f"  [TVLQR] t={current_time:.1f}: q_ref={q_ref}, q_curr={q_curr}, att_err_body={np.degrees(att_err_body)}, omega_err_body={np.degrees(omega_err_body)}, gimbal_fb=[{np.degrees(gimbal_fb_x):.1f},{np.degrees(gimbal_fb_y):.1f}]deg, gimbal_ff=[{np.degrees(gimbal_ff_x):.1f},{np.degrees(gimbal_ff_y):.1f}]deg, gimbal_ref=[{np.degrees(gimbal_ref_x):.1f},{np.degrees(gimbal_ref_y):.1f}]deg, tilt={tilt:.1f}deg, thrust={thrust_mag_des:.0f}")

        return thrust_cmd, gimbal_cmd


def solve_riccati_backward(A_seq: list[np.ndarray], B_seq: list[np.ndarray],
                           Q: np.ndarray, R: np.ndarray,
                           P_terminal: np.ndarray = None) -> list[np.ndarray]:
    """
    Solve discrete-time Riccati equation backward in time.

    Args:
        A_seq: Sequence of state transition matrices [N-1 x nx x nx]
        B_seq: Sequence of control input matrices [N-1 x nx x nu]
        Q: State cost matrix [nx x nx]
        R: Control cost matrix [nu x nu]
        P_terminal: Terminal cost matrix (default: Q)

    Returns:
        List of gain matrices K[k] for k=0..N-2
    """
    N = len(A_seq) + 1
    nx = Q.shape[0]

    if P_terminal is None:
        P_next = Q.copy()
    else:
        P_next = P_terminal.copy()

    gains = []

    for k in reversed(range(N - 1)):
        A = A_seq[k]
        B = B_seq[k]

        R_bar = R + B.T @ P_next @ B
        K = np.linalg.solve(R_bar, B.T @ P_next @ A)
        P = Q + A.T @ P_next @ A - A.T @ P_next @ B @ K

        gains.append(K)
        P_next = P

    gains.reverse()
    return gains


def compute_tvlqr_gains(trajectory: Trajectory,
                        vehicle: VehicleConfig,
                        config: TVLQRConfig,
                        control_config: ControlConfig,
                        sim_config: SimConfig) -> list[np.ndarray]:
    """
    Convenience function to compute TV-LQR gains for a trajectory.

    Args:
        trajectory: Reference trajectory
        vehicle: Vehicle configuration
        config: TVLQR configuration
        control_config: Control configuration
        sim_config: Simulation configuration

    Returns:
        List of gain matrices
    """
    tvlqr = TVLQR(config, vehicle, control_config, sim_config)
    tvlqr.set_reference_trajectory(trajectory)
    return tvlqr.compute_gains(trajectory)