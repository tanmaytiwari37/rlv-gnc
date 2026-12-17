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

from dataclasses import dataclass

import numpy as np

from ..core.config import ControlConfig, SimConfig, VehicleConfig
from ..core.quaternion import (
    quat_between_vectors,
    quat_to_dcm,
)
from ..dynamics.rigid_body_6dof import (
    IDX_OMEGA,
    IDX_POS,
    IDX_QUAT,
    IDX_VEL,
)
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

        # Outer loop acceleration rate limit (m/s^3) - conservative for limited gimbal rate
        # Max angular accel ~0.13 rad/s^2, thrust accel ~13 m/s^2 -> max lateral accel rate ~1.7 m/s^3
        # Use 5.0 m/s^3 to allow fast outer loop corrections to compensate for Reference Governor lag
        # The hard constraint (80% gimbal margin) prevents exceeding gimbal authority
        self.max_accel_rate = 5.0  # m/s^3

        # Gimbal rate limit (rad/s) - matches actuator
        self.gimbal_rate_max = np.radians(vehicle.gimbal_rate_max_deg_s)  # 20 deg/s = 0.349 rad/s

        # Reference trajectory
        self.reference_trajectory: Trajectory | None = None

        # Outer loop gain schedule: [K(t) for each time step] - 3x6
        self.gain_schedule: list[np.ndarray] = []

        # Previous desired net acceleration for rate limiting (legacy)
        self.a_des_I_prev: np.ndarray | None = None

        # Previous outer loop correction for rate limiting
        self.a_cmd_correction_prev: np.ndarray | None = None

        # Previous gimbal command for rate limiting
        self.gimbal_cmd_prev: np.ndarray | None = None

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
        Compute cascaded TV-LQR + Gimbal PD control command (q_des tracking).

        Architecture:
        - Outer loop (TV-LQR): Position/Velocity control (6 states)
          -> desired NET acceleration in inertial frame
        - Inner loop: Track DESIRED attitude (q_des) from corrected thrust direction
          using PD feedback
          Gimbal axis mapping (from dynamics: engine at [-10,0,0]):
            - gimbal_x (index 0, δx) -> Mz = -10*T*δx (yaw moment) -> controls body Z (yaw)
            - gimbal_y (index 1, δy) -> My = +10*T*δy (pitch moment) -> controls body Y (pitch)
          Feedback: PD on attitude error vs q_des with correct axis mapping and signs
            - Pitch error (body Y) -> gimbal_y (positive sign: +Kp * pitch_err + Kd * pitch_rate_err)
            - Yaw error (body Z) -> gimbal_x (positive sign: +Kp * yaw_err + Kd * yaw_rate_err)
          Feedforward: gimbal from outer loop acceleration correction in DESIRED body frame
          (Feedforward is now consistent with q_des since both use corrected thrust direction)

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
        _ = thrust_accel_ref_I + g_vec

        # Anti-windup: Limit THRUST VECTOR in body frame to achievable range
        # Work in REFERENCE BODY FRAME for gimbal authority limits
        gimbal_max_rad = np.radians(self.vehicle.gimbal_max_deg)
        min_thrust = self.vehicle.thrust_min
        max_thrust = self.vehicle.thrust_max

        # Transform correction to reference body frame for anti-windup
        C_BI_ref = ref_point.C_IB().T  # Inertial to body
        a_cmd_B_ref = C_BI_ref @ a_cmd_correction

        # Current reference thrust vector in body frame
        thrust_vec_ref_B = C_BI_ref @ thrust_vec_ref_I  # Should be [ref_point.thrust, 0, 0]

        # Desired thrust vector in body frame = reference + correction * mass
        thrust_vec_des_B = thrust_vec_ref_B + a_cmd_B_ref * ref_point.mass

        # Clip thrust magnitude to [min_thrust, max_thrust]
        thrust_mag_des = np.linalg.norm(thrust_vec_des_B)
        if thrust_mag_des < min_thrust:
            thrust_vec_des_B = thrust_vec_des_B * (min_thrust / (thrust_mag_des + 1e-12))
        elif thrust_mag_des > max_thrust:
            thrust_vec_des_B = thrust_vec_des_B * (max_thrust / thrust_mag_des)
        thrust_mag_des = np.linalg.norm(thrust_vec_des_B)

        # Clip lateral components to gimbal authority: sqrt(ty^2 + tz^2) <= T * sin(gimbal_max)
        # For small angles: |ty|, |tz| <= T * gimbal_max_rad
        max_lat_thrust = thrust_mag_des * gimbal_max_rad
        lat_thrust_mag = np.sqrt(thrust_vec_des_B[1]**2 + thrust_vec_des_B[2]**2)
        if lat_thrust_mag > max_lat_thrust:
            scale = max_lat_thrust / lat_thrust_mag
            thrust_vec_des_B[1] *= scale
            thrust_vec_des_B[2] *= scale

        # Convert back to thrust acceleration in inertial frame
        thrust_accel_des_I = C_IB_ref @ thrust_vec_des_B / ref_point.mass

        # Compute outer loop correction (desired - reference)
        a_cmd_correction = thrust_accel_des_I - thrust_accel_ref_I

        # CONSTRAIN: Zero out crossrange (y-axis) correction to prevent yaw commands
        a_cmd_correction[1] = 0.0

        # Rate limit the CORRECTION change to match inner loop bandwidth
        # This prevents outer loop from commanding faster changes than inner loop can track
        if hasattr(self, 'a_cmd_correction_prev') and self.a_cmd_correction_prev is not None:
            da_corr = a_cmd_correction - self.a_cmd_correction_prev
            da_max = self.max_accel_rate * self.dt
            da_norm = np.linalg.norm(da_corr[1:3])  # Lateral components only
            if da_norm > da_max:
                scale = da_max / da_norm
                a_cmd_correction[1:3] = self.a_cmd_correction_prev[1:3] + scale * da_corr[1:3]
            da_vert = abs(a_cmd_correction[0] - self.a_cmd_correction_prev[0])
            if da_vert > da_max:
                a_cmd_correction[0] = (
                    self.a_cmd_correction_prev[0]
                    + np.sign(a_cmd_correction[0] - self.a_cmd_correction_prev[0]) * da_max
                )
        self.a_cmd_correction_prev = a_cmd_correction.copy()

        # Apply rate-limited correction to get desired thrust acceleration
        thrust_accel_des_I = thrust_accel_ref_I + a_cmd_correction

        # HARD CONSTRAINT: Limit thrust direction deviation from reference to gimbal authority
        # The inner loop can only track q_des if it's within gimbal_max of q_ref
        thrust_dir_des_I = thrust_accel_des_I / (np.linalg.norm(thrust_accel_des_I) + 1e-12)
        thrust_dir_ref_I = thrust_accel_ref_I / (np.linalg.norm(thrust_accel_ref_I) + 1e-12)
        cos_angle = np.clip(np.dot(thrust_dir_des_I, thrust_dir_ref_I), -1.0, 1.0)
        angle = np.arccos(cos_angle)
        max_angle = gimbal_max_rad * 0.8  # 80% of gimbal authority for margin
        if angle > max_angle:
            # Project desired thrust direction onto cone around reference direction
            # thrust_dir_des = cos(max_angle) * thrust_dir_ref + sin(max_angle) * ortho_component
            ortho = thrust_dir_des_I - cos_angle * thrust_dir_ref_I
            ortho_norm = np.linalg.norm(ortho)
            if ortho_norm > 1e-12:
                thrust_dir_des_I = (
                    np.cos(max_angle) * thrust_dir_ref_I
                    + np.sin(max_angle) * ortho / ortho_norm
                )
            else:
                thrust_dir_des_I = thrust_dir_ref_I
            # Preserve thrust magnitude
            thrust_accel_des_I = thrust_dir_des_I * np.linalg.norm(thrust_accel_des_I)
            # Recompute correction after constraint (for feedforward consistency)
            a_cmd_correction = thrust_accel_des_I - thrust_accel_ref_I

        # Desired NET acceleration (for reference) - unused
        _ = thrust_accel_des_I + g_vec

        # --- INNER LOOP: q_des Tracking with Feedforward (corrected architecture) ---
        thrust_accel_des_mag = np.linalg.norm(thrust_accel_des_I)

        if thrust_accel_des_mag > 1e-3:
            thrust_dir_des_I = thrust_accel_des_I / thrust_accel_des_mag
        else:
            thrust_dir_des_I = np.array([1.0, 0.0, 0.0])  # Default: vertical up

        # Desired attitude: body x-axis aligns with desired thrust direction
        q_des = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I)

        # Desired angular rate: from reference trajectory (q_des rate of change)
        # The reference trajectory has omega_des computed from LCvX thrust direction rate
        if self.reference_trajectory is not None:
            ref_point = self.reference_trajectory.interpolate(current_time)
            # ref_point.omega_B is the reference trajectory's desired angular rate in body frame
            omega_des = ref_point.omega_B.copy()
        else:
            omega_des = np.array([0.0, 0.0, 0.0])

        # Reference mass for feedforward computation (unused)
        _ = ref_point.mass

        # Current state
        q_curr = nav_state[IDX_QUAT]
        omega_curr = nav_state[IDX_OMEGA]

        # Attitude error: q_err = q_curr^-1 * q_des (error in body frame)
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

        # Body Y = pitch, Body Z = yaw (FRD: x=forward, y=right, z=down)
        # att_err_body[1] = pitch error, att_err_body[2] = yaw error

        # Angular rate error for rate tracking feedforward
        # Reference Governor (low-pass) provides SMOOTH omega_des.
        # Use PURE DAMPING (blend=0) for maximum stability with smooth reference.
        # The outer loop TV-LQR corrections (fast rate limit) will compensate for lag.
        omega_err_body = omega_des - omega_curr
        blend = 0.0  # Blend factor: 0 = pure damping, 1 = pure rate tracking feedforward

        # --- Feedforward gimbal: ZERO for q_des tracking architecture ---
        # q_des is defined as the attitude that aligns body x-axis with desired thrust direction.
        # If body perfectly tracks q_des, the thrust vector in body frame is [T, 0, 0], requiring zero gimbal.
        # The feedforward from outer loop correction is inconsistent with this architecture.
        # Reference trajectory gimbal (from LCvX) is also zero since LCvX has no attitude dynamics.
        gimbal_ff_x = 0.0
        gimbal_ff_y = 0.0

        # --- Feedback gimbal: PD on attitude error vs q_des with BLENDED rate tracking/damping ---
        # Gimbal mapping (engine at [-10,0,0] in FRD body frame):
        #   T_body ≈ [T, T*δx, T*δy] for small angles (δx=gimbal_x, δy=gimbal_y)
        #   M = r × T = [0, +10*T*δy, -10*T*δx]
        #   → δy (gimbal_y, index 1) controls pitch (My): +δy → +My (pitch UP)
        #   → δx (gimbal_x, index 0) controls yaw (Mz): +δx → -Mz (yaw LEFT)
        #
        # Attitude error: q_err = q_curr^-1 * q_des (rotation from current to desired body frame)
        # For Hamilton scalar-first [w, x, y, z] with q_{I←B}:
        #   qy > 0 → rotation about +y (body Y) → pitch UP (nose from +z/DOWN towards +x/FORWARD)
        #   qz > 0 → rotation about +z (body Z) → yaw RIGHT (nose from +x/FORWARD towards +y/RIGHT)
        # att_err_body = 2 * q_err_vec (small angle approx)
        #   att_err_body[1] > 0 → desired is pitched UP relative to current
        #   att_err_body[2] > 0 → desired is yawed RIGHT relative to current
        #
        # To pitch UP: need My > 0 → δy > 0 → gimbal_y > 0 (POSITIVE for positive pitch error)
        # To yaw RIGHT: need Mz > 0 → δx < 0 → gimbal_x < 0 (NEGATIVE for positive yaw error)
        #
        # BLENDED: Kp * att_err + Kd * (blend * omega_err - (1-blend) * omega_curr)
        # = Kp * att_err + Kd * (blend * omega_des - omega_curr)
        # This gives partial rate tracking feedforward while maintaining damping stability
        gimbal_fb_y_raw = (
            +self.Kp_gimbal * att_err_body[1]
            + self.Kd_gimbal * (blend * omega_err_body[1] - (1.0 - blend) * omega_curr[1])
        )
        gimbal_fb_x_raw = (
            -self.Kp_gimbal * att_err_body[2]
            - self.Kd_gimbal * (blend * omega_err_body[2] - (1.0 - blend) * omega_curr[2])
        )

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

        # --- Reference trajectory gimbal feedforward (for initial trim) ---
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

        # Thrust command: use COMPUTED thrust magnitude from outer loop (thrust_accel_des_I * mass)
        thrust_mag_des = np.linalg.norm(thrust_accel_des_I) * ref_point.mass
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
            print(
                f"  [TVLQR] t={current_time:.1f}: q_des={q_des}, q_curr={q_curr}, "
                f"att_err_body={np.degrees(att_err_body)}, "
                f"omega_err_body={np.degrees(omega_err_body)}, "
                f"gimbal_fb=[{np.degrees(gimbal_fb_x):.1f},{np.degrees(gimbal_fb_y):.1f}]deg, "
                f"gimbal_ff=[{np.degrees(gimbal_ff_x):.1f},{np.degrees(gimbal_ff_y):.1f}]deg, "
                f"gimbal_ref=[{np.degrees(gimbal_ref_x):.1f},{np.degrees(gimbal_ref_y):.1f}]deg, "
                f"tilt={tilt:.1f}deg, thrust={thrust_mag_des:.0f}"
            )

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
    _ = Q.shape[0]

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