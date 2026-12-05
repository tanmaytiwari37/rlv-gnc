"""
Cascaded TV-LQR Controller for 6-DOF RLV Landing

Architecture:
- Outer loop (PD): Position/Velocity control (6 states) -> desired NET acceleration correction in inertial frame
  Gains derived from bandwidth: ω_outer = 0.2 rad/s, ζ_outer = 0.8
  a_corr = -Kp_o * pos_err - Kv_o * vel_err
- Inner loop (PD): Track DESIRED attitude (q_des) from corrected thrust direction using PD feedback
  Gains derived from gimbal authority: ω_inner ≈ 0.7 rad/s, ζ_inner = 0.8

Gimbal mapping (engine at [-10, 0, 0] in FRD body frame):
- gimbal_x (δx) -> Mz = -10*T*δx (yaw moment) -> controls body Z (yaw)
- gimbal_y (δy) -> My = +10*T*δy (pitch moment) -> controls body Y (pitch)

Frames:
- UEN Inertial: x=Up, y=East, z=North (downrange)
- FRD Body: x=Forward, y=Right, z=Down
- Quaternion q_I←B (scalar-first): rotates body frame to inertial frame
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, List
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
from ..guidance.trajectory import Trajectory, TrajectoryPoint
from ..dynamics.rigid_body_6dof import (
    State6DOF,
    IDX_POS,
    IDX_VEL,
    IDX_QUAT,
    IDX_OMEGA,
    compute_mass,
    compute_inertia,
)


@dataclass
class CascadeConfig:
    """Configuration for Cascaded PD controller."""
    # Outer loop: bandwidth-based gains (not Q/R)
    omega_outer: float = 0.2    # rad/s (must be <= omega_inner / 3)
    zeta_outer: float = 0.8     # damping ratio

    # Inner loop: PD feedback tracking DESIRED attitude (q_des)
    Kp_gimbal: float = 20.0     # Gimbal proportional gain [rad/rad]
    Kd_gimbal: float = 5.0      # Gimbal derivative gain [rad/(rad/s)]

    # Control rate for discretization
    control_rate: float = 50.0  # Hz

    # Finite difference step for linearization
    fd_eps: float = 1e-6

    # Outer loop acceleration rate limit (m/s^3)
    max_accel_rate: float = 1.0

    # Gimbal rate limit (rad/s) - matches actuator
    gimbal_rate_max_deg_s: float = 20.0


class CascadeController:
    """
    Cascaded PD Controller for 6-DOF RLV.

    Outer loop: PD on position/velocity (6 states) -> desired NET acceleration in inertial frame
      a_corr = -Kp_o * pos_err - Kv_o * vel_err
      Kp_o = omega_outer^2, Kv_o = 2 * zeta_outer * omega_outer

    Inner loop: Track DESIRED attitude (q_des) from corrected thrust direction using PD feedback

    Gimbal axis mapping (from dynamics: engine at [-10, 0, 0]):
    - gimbal_x (index 0, δx) -> Mz = -10*T*δx (yaw moment) -> controls body Z (yaw)
    - gimbal_y (index 1, δy) -> My = +10*T*δy (pitch moment) -> controls body Y (pitch)

    Feedback: PD on attitude error vs q_des with correct axis mapping and signs
    - Pitch error (body Y) -> gimbal_y (positive sign: +Kp * pitch_err + Kd * pitch_rate_err)
    - Yaw error (body Z) -> gimbal_x (negative sign: -Kp * yaw_err - Kd * yaw_rate_err)

    Feedforward: ZERO for q_des tracking architecture
    """

    def __init__(self, config: CascadeConfig, vehicle: VehicleConfig,
                 control: ControlConfig, sim: SimConfig):
        self.config = config
        self.vehicle = vehicle
        self.control_config = control
        self.sim = sim

        # Discretization time step
        self.dt = 1.0 / config.control_rate

        # Inner loop: Gimbal PD gains
        self.Kp_gimbal = config.Kp_gimbal
        self.Kd_gimbal = config.Kd_gimbal

        # Engine offset
        self.engine_offset = np.array(vehicle.engine_offset)  # [-10, 0, 0]

        # Inner loop natural frequency (for bandwidth check)
        I_pitch = vehicle.inertia_wet[1]  # 4e6 kg m²
        T_nominal = 200000.0  # N (typical thrust during descent)
        gimbal_max_rad = np.radians(vehicle.gimbal_max_deg)  # 0.26 rad
        alpha_max = (10.0 * T_nominal * gimbal_max_rad) / I_pitch  # ~0.13 rad/s²
        self.omega_inner = np.sqrt(alpha_max / gimbal_max_rad)  # ~0.7 rad/s

        # Outer loop gains from bandwidth spec
        self.omega_outer = config.omega_outer
        self.zeta_outer = config.zeta_outer
        self.Kp_outer = self.omega_outer ** 2
        self.Kv_outer = 2.0 * self.zeta_outer * self.omega_outer

        # Bandwidth separation check
        if self.omega_outer > self.omega_inner / 3.0:
            raise ValueError(
                f"Cascade bandwidth separation violated: "
                f"omega_outer={self.omega_outer:.3f} > omega_inner/3={self.omega_inner/3:.3f}"
            )

        print(f"  Outer loop: omega_outer={self.omega_outer:.3f}, zeta_outer={self.zeta_outer:.3f}")
        print(f"  Derived gains: Kp_o={self.Kp_outer:.4f} s^-2, Kv_o={self.Kv_outer:.4f} s^-1")
        print(f"  Inner loop: omega_inner={self.omega_inner:.3f} rad/s")
        print(f"  Separation ratio: {self.omega_inner / self.omega_outer:.1f}x (need >= 3)")

        # Outer loop acceleration rate limit (m/s^3)
        self.max_accel_rate = config.max_accel_rate

        # Gimbal rate limit (rad/s) - matches actuator
        self.gimbal_rate_max = np.radians(config.gimbal_rate_max_deg_s)

        # Reference trajectory
        self.reference_trajectory: Optional[Trajectory] = None

        # Previous outer loop correction for rate limiting
        self.a_cmd_correction_prev: Optional[np.ndarray] = None

        # Previous gimbal command for rate limiting
        self.gimbal_cmd_prev: Optional[np.ndarray] = None

        # Anti-windup state for inner loop feedback
        self.gimbal_fb_integral = np.zeros(2)  # [pitch, yaw] integral
        self.gimbal_fb_max = np.radians(30.0)  # Max feedback contribution

        # Last computed q_des for logging
        self.last_q_des: Optional[np.ndarray] = None

    def set_reference_trajectory(self, trajectory: Trajectory):
        """Set reference trajectory for control computation."""
        self.reference_trajectory = trajectory

    def compute_control(self, current_state: np.ndarray,
                        current_time: float,
                        nav_state: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Compute cascaded PD + Gimbal PD control command (q_des tracking).

        Architecture:
        - Outer loop (PD): Position/Velocity control -> desired NET acceleration correction
        - Inner loop: Track DESIRED attitude (q_des) from corrected thrust direction using PD feedback

        Args:
            current_state: Current 13-state [r_I, v_I, q_IB, omega_B]
            current_time: Current simulation time [s]
            nav_state: Navigation state estimate [13]

        Returns:
            (thrust_cmd, gimbal_cmd)
        """
        if self.reference_trajectory is None:
            return self.vehicle.thrust_min / self.vehicle.thrust_max, np.zeros(3)

        t_rel = current_time
        ref_point = self.reference_trajectory.interpolate(t_rel)

        # --- OUTER LOOP: PD on position/velocity (6 states) ---
        # Error state (6): [r_err, v_err]
        r_err = nav_state[IDX_POS] - ref_point.r_I
        v_err = nav_state[IDX_VEL] - ref_point.v_I

        # Desired acceleration correction: a_corr = -Kp_o * pos_err - Kv_o * vel_err
        a_cmd_correction = -self.Kp_outer * r_err - self.Kv_outer * v_err

        # Reference thrust acceleration in inertial frame
        C_IB_ref = ref_point.C_IB()
        thrust_vec_ref_I = C_IB_ref @ np.array([ref_point.thrust, 0.0, 0.0])
        thrust_accel_ref_I = thrust_vec_ref_I / ref_point.mass

        # Reference NET acceleration in inertial frame (thrust_accel + gravity)
        g_vec = np.array([-9.81, 0.0, 0.0])
        a_ref_I = thrust_accel_ref_I + g_vec

        # Anti-windup: Limit THRUST VECTOR in body frame to achievable range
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

        # Clip lateral components to gimbal authority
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
        if self.a_cmd_correction_prev is not None:
            da_corr = a_cmd_correction - self.a_cmd_correction_prev
            da_max = self.max_accel_rate * self.dt
            da_norm = np.linalg.norm(da_corr[1:3])  # Lateral components only
            if da_norm > da_max:
                scale = da_max / da_norm
                a_cmd_correction[1:3] = self.a_cmd_correction_prev[1:3] + scale * da_corr[1:3]
            da_vert = abs(a_cmd_correction[0] - self.a_cmd_correction_prev[0])
            if da_vert > da_max:
                a_cmd_correction[0] = self.a_cmd_correction_prev[0] + np.sign(a_cmd_correction[0] - self.a_cmd_correction_prev[0]) * da_max
        self.a_cmd_correction_prev = a_cmd_correction.copy()

        # Apply rate-limited correction to get desired thrust acceleration
        thrust_accel_des_I = thrust_accel_ref_I + a_cmd_correction

        # HARD CONSTRAINT: Limit thrust direction deviation from reference to gimbal authority
        thrust_dir_des_I = thrust_accel_des_I / (np.linalg.norm(thrust_accel_des_I) + 1e-12)
        thrust_dir_ref_I = thrust_accel_ref_I / (np.linalg.norm(thrust_accel_ref_I) + 1e-12)
        cos_angle = np.clip(np.dot(thrust_dir_des_I, thrust_dir_ref_I), -1.0, 1.0)
        angle = np.arccos(cos_angle)
        max_angle = gimbal_max_rad * 0.8  # 80% of gimbal authority for margin
        if angle > max_angle:
            ortho = thrust_dir_des_I - cos_angle * thrust_dir_ref_I
            ortho_norm = np.linalg.norm(ortho)
            if ortho_norm > 1e-12:
                thrust_dir_des_I = np.cos(max_angle) * thrust_dir_ref_I + np.sin(max_angle) * ortho / ortho_norm
            else:
                thrust_dir_des_I = thrust_dir_ref_I
            thrust_accel_des_I = thrust_dir_des_I * np.linalg.norm(thrust_accel_des_I)
            a_cmd_correction = thrust_accel_des_I - thrust_accel_ref_I

        # Desired NET acceleration (for reference)
        a_des_I = thrust_accel_des_I + g_vec

        # --- INNER LOOP: q_des Tracking ---
        thrust_accel_des_mag = np.linalg.norm(thrust_accel_des_I)

        if thrust_accel_des_mag > 1e-3:
            thrust_dir_des_I = thrust_accel_des_I / thrust_accel_des_mag
        else:
            thrust_dir_des_I = np.array([1.0, 0.0, 0.0])  # Default: vertical up

        # Desired attitude: body x-axis aligns with desired thrust direction
        q_des = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I)
        self.last_q_des = q_des.copy()

        # Desired angular rate: ZERO (pure rate damping)
        # Using FOH reference omega_des causes spikes at node boundaries from finite-differencing.
        # With blend=0, this gives gimbal = Kp*θ_err - Kd*ω_curr (pure damping)
        omega_des = np.array([0.0, 0.0, 0.0])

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
            # Short rotation: if q0 < 0, flip the error vector
            att_err_body = -2.0 * q_err[1:]

        # Body Y = pitch, Body Z = yaw (FRD: x=forward, y=right, z=down)
        # att_err_body[1] = pitch error, att_err_body[2] = yaw error

        # Angular rate error
        omega_err_body = omega_des - omega_curr
        blend = 0.0  # Pure damping

        # Feedforward gimbal: ZERO for q_des tracking architecture
        gimbal_ff_x = 0.0
        gimbal_ff_y = 0.0

        # Feedback gimbal: PD on attitude error vs q_des
        # Gimbal mapping (engine at [-10,0,0] in FRD body frame):
        #   T_body ≈ [T, T*δx, T*δy] for small angles (δx=gimbal_x, δy=gimbal_y)
        #   M = r × T = [0, +10*T*δy, -10*T*δx]
        #   → δy (gimbal_y, index 1) controls pitch (My): +δy → +My (pitch UP)
        #   → δx (gimbal_x, index 0) controls yaw (Mz): +δx → -Mz (yaw LEFT)
        gimbal_fb_y_raw =  +self.Kp_gimbal * att_err_body[1] + self.Kd_gimbal * (blend * omega_err_body[1] - (1.0 - blend) * omega_curr[1])
        gimbal_fb_x_raw =  -self.Kp_gimbal * att_err_body[2] - self.Kd_gimbal * (blend * omega_err_body[2] - (1.0 - blend) * omega_curr[2])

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

        # Reference trajectory gimbal feedforward (for initial trim)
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
            dgimbal_max = self.gimbal_rate_max * self.dt
            dgimbal_norm = np.linalg.norm(dgimbal[:2])
            if dgimbal_norm > dgimbal_max:
                scale = dgimbal_max / dgimbal_norm
                gimbal_des[:2] = self.gimbal_cmd_prev[:2] + scale * dgimbal[:2]
        self.gimbal_cmd_prev = gimbal_des.copy()

        # Thrust command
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
            print(f"  [CASCADE] t={current_time:.1f}: q_des={q_des}, q_curr={q_curr}, att_err_body={np.degrees(att_err_body)}, omega_err_body={np.degrees(omega_err_body)}, gimbal_fb=[{np.degrees(gimbal_fb_x):.1f},{np.degrees(gimbal_fb_y):.1f}]deg, gimbal_ff=[{np.degrees(gimbal_ff_x):.1f},{np.degrees(gimbal_ff_y):.1f}]deg, gimbal_ref=[{np.degrees(gimbal_ref_x):.1f},{np.degrees(gimbal_ref_y):.1f}]deg, tilt={tilt:.1f}deg, thrust={thrust_mag_des:.0f}")

        return thrust_cmd, gimbal_cmd


def solve_riccati_backward(A_seq: List[np.ndarray], B_seq: List[np.ndarray],
                           Q: np.ndarray, R: np.ndarray,
                           P_terminal: np.ndarray = None) -> List[np.ndarray]:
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