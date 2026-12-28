"""
Cascaded TV-LQR Controller for 6-DOF RLV Landing

Architecture:
- Outer loop (PID): Position/Velocity control (6 states)
  -> desired NET acceleration correction in inertial frame
  Gains derived from triple pole at ω_outer:
    Kp = 3*ω_outer^2, Kv = 3*ω_outer, Ki = ω_outer^3
  a_corr = -Kp * pos_err - Kv * vel_err - Ki * ∫pos_err dt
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

import logging
from dataclasses import dataclass

import numpy as np

from ..core.config import ControlConfig, SimConfig, VehicleConfig
from ..core.quaternion import (
    quat_between_vectors,
    quat_mul,
    quat_to_dcm,
)
from ..dynamics.rigid_body_6dof import (
    IDX_MASS,
    IDX_OMEGA,
    IDX_POS,
    IDX_QUAT,
    IDX_VEL,
    compute_inertia,
)
from ..guidance.trajectory import Trajectory

logger = logging.getLogger(__name__)


@dataclass
class CascadeConfig:
    """Configuration for Cascaded PID controller."""
    # Outer loop horizontal: triple pole at omega_outer (for horizontal axes y, z)
    # Kp = 3*ω_outer^2, Kv = 3*ω_outer, Ki = ω_outer^3
    omega_outer: float = 0.1    # rad/s (must be <= omega_inner / 3)

    # Outer loop vertical: triple pole at omega_v (for vertical axis x = Up)
    # Vertical acts through throttle directly, can be faster than horizontal
    # Kp_v = 3*ω_v^2, Kd_v = 3*ω_v, Ki_v = ω_v^3
    omega_v: float = 1.0        # rad/s (from stability analysis, max 1/(10*tau_throttle))

    # Inner loop: bandwidth-based gains (computed per-call from current mass/inertia)
    omega_inner: float = 0.7    # rad/s target inner-loop bandwidth
    zeta_inner: float = 0.8     # inner-loop damping ratio

    # Control rate for discretization
    control_rate: float = 50.0  # Hz

    # Finite difference step for linearization
    fd_eps: float = 1e-6

    # Gimbal rate limit (rad/s) - matches actuator
    gimbal_rate_max_deg_s: float = 20.0

    # Max tilt angle from guidance (deg) - clamp q_des to this
    max_tilt_deg: float = 30.0

    # Tilt-only (reduced-attitude) desired attitude. A single gimballed engine produces no roll torque, so the
    # vehicle's roll is uncontrolled. True: q_des keeps the CURRENT roll and only re-points the body x-axis
    # (roll error = 0, pitch/yaw errors about the actual body axes). False: legacy q_des with zero roll, whose
    # roll error grows with any initial roll rate and rotates the pitch/yaw errors into the wrong gimbal axes.
    tilt_only_attitude: bool = True

    # Terminal descent configuration
    terminal_altitude: float = 5.0   # m: switch to terminal mode below this altitude
    v_td: float = -0.75              # m/s: terminal vertical velocity (negative = down)
    k_v: float = 1.0                 # s^-1: terminal vertical velocity gain
    k_iv: float = 0.25               # s^-1: terminal vertical integral gain

    # Suppress gain printout (for Monte Carlo workers)
    verbose: bool = True


class CascadeController:
    """
    Cascaded PID Controller for 6-DOF RLV.

    Outer loop: PID on position/velocity (6 states) -> desired NET acceleration in inertial frame
      a_corr = -Kp * pos_err - Kv * vel_err - Ki * ∫pos_err dt
      Gains from triple pole at ω_outer:
        Kp = 3 * ω_outer^2, Kv = 3 * ω_outer, Ki = ω_outer^3
      For ω_outer = 0.2: Kp = 0.12, Kv = 0.6, Ki = 0.008

    Inner loop: Track DESIRED attitude (q_des) from corrected thrust direction using PD feedback.
    Gains are recomputed per-call from current mass/inertia to maintain constant bandwidth:
      a_eff = l * T / J
      Kp = ω_inner^2 / a_eff
      Kd = 2 * ζ_inner * ω_inner / a_eff

    Gimbal axis mapping (from dynamics: engine at [-10, 0, 0]):
    - gimbal_x (index 0, δx) -> Mz = -10*T*δx (yaw moment) -> controls body Z (yaw)
    - gimbal_y (index 1, δy) -> My = +10*T*δy (pitch moment) -> controls body Y (pitch)

    Feedback: PD on attitude error vs q_des with correct axis mapping and signs
    - Pitch error (body Y) -> gimbal_y (positive sign: +Kp * pitch_err + Kd * pitch_rate_err)
    - Yaw error (body Z) -> gimbal_x (negative sign: -Kp * yaw_err - Kd * yaw_rate_err)

    Feedforward: ZERO for q_des tracking architecture

    Anti-windup: Don't integrate when thrust magnitude is clipped or q_des tilt clamp is active.
    Clamp |Ki * ∫pos_err| <= 1.0 m/s² per axis.
    Reset integrator when entering terminal mode.
    """

    def __init__(self, config: CascadeConfig, vehicle: VehicleConfig,
                 control: ControlConfig, sim: SimConfig):
        self.config = config
        self.vehicle = vehicle
        self.control_config = control
        self.sim = sim

        # Discretization time step
        self.dt = 1.0 / config.control_rate

        # Engine offset
        self.engine_offset = np.array(vehicle.engine_offset)  # [-10, 0, 0]

        # Inner loop target bandwidth (from config, not computed)
        self.omega_inner = config.omega_inner
        self.zeta_inner = config.zeta_inner

        # Outer loop HORIZONTAL gains (y, z axes) from triple pole at omega_outer
        self.omega_outer = config.omega_outer
        self.Kp_horiz = 3.0 * self.omega_outer ** 2
        self.Kv_horiz = 3.0 * self.omega_outer
        self.Ki_horiz = self.omega_outer ** 3

        # Outer loop VERTICAL gains (x = Up axis) from triple pole at omega_v
        # Vertical acts through throttle directly, can be faster
        self.omega_v = config.omega_v
        self.Kp_vert = 3.0 * self.omega_v ** 2
        self.Kd_vert = 3.0 * self.omega_v
        self.Ki_vert = self.omega_v ** 3

        # Bandwidth separation check: horizontal must satisfy omega_outer <= omega_inner / 3
        if self.omega_outer > self.omega_inner / 3.0:
            raise ValueError(
                f"Cascade bandwidth separation violated: "
                f"omega_outer={self.omega_outer:.3f} > omega_inner/3={self.omega_inner/3:.3f}"
            )
        # Vertical constraint: omega_v <= 1/(10*tau_throttle)
        tau_throttle = 0.1  # from actuators.py
        if self.omega_v > 1.0 / (10.0 * tau_throttle):
            raise ValueError(
                f"Vertical bandwidth constraint violated: "
                f"omega_v={self.omega_v:.3f} > 1/(10*tau_throttle)={1.0/(10.0*tau_throttle):.3f}"
            )

        if config.verbose:
            print(f"  Outer loop horizontal: omega_outer={self.omega_outer:.3f} rad/s")
            print(
                f"  Derived gains (triple pole): "
                f"Kp={self.Kp_horiz:.4f} s^-2, "
                f"Kv={self.Kv_horiz:.4f} s^-1, "
                f"Ki={self.Ki_horiz:.6f} s^-3"
            )
            print(f"  Outer loop vertical: omega_v={self.omega_v:.3f} rad/s")
            print(
                f"  Derived gains (triple pole): "
                f"Kp_v={self.Kp_vert:.4f} s^-2, "
                f"Kd_v={self.Kd_vert:.4f} s^-1, "
                f"Ki_v={self.Ki_vert:.6f} s^-3"
            )
            print(
                f"  Inner loop: omega_inner={self.omega_inner:.3f} rad/s, "
                f"zeta_inner={self.zeta_inner:.3f}"
            )
            print(
                f"  Separation ratio: "
                f"{self.omega_inner / self.omega_outer:.1f}x (need >= 3)"
            )

        # Gimbal rate limit (rad/s) - matches actuator
        self.gimbal_rate_max = np.radians(config.gimbal_rate_max_deg_s)

        # Max tilt angle from guidance (rad)
        self.max_tilt_rad = np.radians(config.max_tilt_deg)

        # Terminal descent configuration
        self.terminal_altitude = config.terminal_altitude
        self.v_td = config.v_td
        self.k_v = config.k_v
        self.k_iv = config.k_iv

        # Reference trajectory
        self.reference_trajectory: Trajectory | None = None

        # Previous gimbal command for rate limiting
        self.gimbal_cmd_prev: np.ndarray | None = None

        # Last computed q_des for logging
        self.last_q_des: np.ndarray | None = None

        # Integral state (3 axes, position/velocity error integral)
        # [0] = vertical (velocity integral in terminal, position integral in normal)
        # [1:3] = horizontal (position integral)
        self.integral_pos_err = np.zeros(3)

        # Terminal mode flag for integrator reset
        self.terminal_mode_prev = False

        # Anti-windup clamps for integral term contribution (m/s^2 per axis)
        self.integral_clamp_vert = 3.0   # Vertical: rejects up to ~20% thrust loss
        self.integral_clamp_horiz = 1.0  # Horizontal: unchanged

    def set_reference_trajectory(self, trajectory: Trajectory):
        """Set reference trajectory for control computation."""
        self.reference_trajectory = trajectory

    def reset_integrators(self):
        """Reset the outer-loop integral state (called when the reference is re-planned)."""
        self.integral_pos_err[:] = 0.0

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

        # --- TERMINAL DESCENT MODE ---
        # Check if we should switch to terminal mode:
        # - Time past reference trajectory end (remove 5m altitude trigger; keep altitude <= 0 as contact)
        _altitude = nav_state[IDX_POS][0]  # UEN: x = up (unused, kept for documentation)
        t_final = self.reference_trajectory.time[-1] if len(self.reference_trajectory.time) > 0 else 0.0
        terminal_mode = (current_time > t_final)  # Only time-based trigger; altitude <= 0 handled by sim loop

        # Current actual vehicle mass
        mass_curr = nav_state[IDX_MASS]

        # Reset integrator when entering terminal mode
        if terminal_mode and not self.terminal_mode_prev:
            self.integral_pos_err[:] = 0.0
        self.terminal_mode_prev = terminal_mode

        if terminal_mode:
            # Terminal mode: vertical PI on velocity, horizontal PID holds pad position
            # Reference: pad at (0,0,0) in UEN (Up=0 = ground), upright, vertical velocity v_td
            r_ref = np.array([0.0, 0.0, 0.0])  # Pad position: Up=0 (ground), East=0, North=0
            v_ref = np.array([self.v_td, 0.0, 0.0])  # vertical down at v_td
            q_ref = np.array([1.0, 0.0, 0.0, 0.0])  # Upright
            omega_ref = np.array([0.0, 0.0, 0.0])

            v_up = nav_state[IDX_VEL][0]
            v_err_vert = self.v_td - v_up
            r_err_lat = nav_state[IDX_POS][1:3] - r_ref[1:3]
            v_err_lat = nav_state[IDX_VEL][1:3] - v_ref[1:3]

            min_accel = self.vehicle.thrust_min / mass_curr
            max_accel = self.vehicle.thrust_max / mass_curr

            # --- Anti-windup detection for terminal mode ---
            # Compute desired accel WITH current integral to check for saturation
            thrust_accel_vert_cur = 9.81 + self.k_v * v_err_vert + self.k_iv * self.integral_pos_err[0]
            thrust_accel_vert_cur = max(thrust_accel_vert_cur, 0.0)
            a_corr_lat_cur = (-self.Kp_horiz * r_err_lat
                              - self.Kv_horiz * v_err_lat
                              - self.Ki_horiz * self.integral_pos_err[1:3])
            thrust_accel_des_I_cur = np.array([thrust_accel_vert_cur, a_corr_lat_cur[0], a_corr_lat_cur[1]])

            accel_mag_cur = np.linalg.norm(thrust_accel_des_I_cur)
            thrust_clipped = (accel_mag_cur > max_accel + 1e-6) or (accel_mag_cur < min_accel - 1e-6)

            # Check if q_des tilt clamp would be active with current integral
            if accel_mag_cur > 1e-3:
                thrust_dir_des_I_cur = thrust_accel_des_I_cur / accel_mag_cur
            else:
                thrust_dir_des_I_cur = np.array([1.0, 0.0, 0.0])
            q_des_cur = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I_cur)
            C_des_cur = quat_to_dcm(q_des_cur)
            x_body_I_cur = C_des_cur[:, 0]
            cos_tilt_cur = np.clip(x_body_I_cur[0], -1.0, 1.0)
            tilt_cur = np.arccos(cos_tilt_cur)
            tilt_clamped = tilt_cur > self.max_tilt_rad

            # Thrust command saturation detection for conditional integration (vertical)
            # Thrust command in [0, 1] - check if it would saturate
            thrust_cmd_pre = (
                (thrust_accel_vert_cur * mass_curr - self.vehicle.thrust_min)
                / (self.vehicle.thrust_max - self.vehicle.thrust_min)
            )
            thrust_saturated = (thrust_cmd_pre <= 0.0 + 1e-6) or (
                thrust_cmd_pre >= 1.0 - 1e-6
            )

            # --- Horizontal: outer-loop PID (position + velocity + integral) ---
            # Anti-windup: don't integrate if thrust clipped OR q_des tilt clamp active
            if not (thrust_clipped or tilt_clamped):
                self.integral_pos_err[1:3] += r_err_lat * self.dt

            # Lateral acceleration correction from PID (horizontal gains)
            a_corr_lat = (-self.Kp_horiz * r_err_lat
                          - self.Kv_horiz * v_err_lat
                          - self.Ki_horiz * self.integral_pos_err[1:3])

            # --- Vertical: PI on velocity error (unchanged terminal gains) ---
            # Anti-windup: don't integrate vertical if thrust clipped OR q_des tilt clamp active
            # Conditional integration: freeze vertical integrator while throttle command saturated at 0 or 1
            if not (thrust_clipped or tilt_clamped or thrust_saturated):
                self.integral_pos_err[0] += v_err_vert * self.dt
            thrust_accel_vert = 9.81 + self.k_v * v_err_vert + self.k_iv * self.integral_pos_err[0]
            thrust_accel_vert = max(thrust_accel_vert, 0.0)

            # Total thrust acceleration vector in inertial frame
            # Vertical component + lateral correction
            thrust_accel_des_I = np.array([thrust_accel_vert, a_corr_lat[0], a_corr_lat[1]])

            # Limit thrust acceleration magnitude
            accel_mag = np.linalg.norm(thrust_accel_des_I)
            if accel_mag > max_accel:
                thrust_accel_des_I = thrust_accel_des_I * (max_accel / accel_mag)
            elif accel_mag < min_accel:
                thrust_accel_des_I = thrust_accel_des_I * (min_accel / (accel_mag + 1e-12))

            # Clamp integral term contribution per axis
            # Vertical: |Ki_v * ∫e| <= 3.0 m/s^2
            # Horizontal: |Ki_h * ∫e| <= 1.0 m/s^2
            vert_contrib = self.Ki_vert * self.integral_pos_err[0]
            if abs(vert_contrib) > self.integral_clamp_vert:
                self.integral_pos_err[0] = (
                    np.sign(vert_contrib) * self.integral_clamp_vert / self.Ki_vert
                )
            for i in range(1, 3):
                horiz_contrib = self.Ki_horiz * self.integral_pos_err[i]
                if abs(horiz_contrib) > self.integral_clamp_horiz:
                    self.integral_pos_err[i] = (
                        np.sign(horiz_contrib) * self.integral_clamp_horiz / self.Ki_horiz
                    )

            # Desired attitude: align body x-axis with thrust direction
            thrust_dir_des_I = thrust_accel_des_I / (np.linalg.norm(thrust_accel_des_I) + 1e-12)
            q_des = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I)

            # Clamp q_des tilt to guidance max_tilt_deg (same as normal mode)
            C_des = quat_to_dcm(q_des)
            x_body_I = C_des[:, 0]  # Body x-axis in inertial frame
            cos_tilt = np.clip(x_body_I[0], -1.0, 1.0)  # cos(tilt) = body-x dot up
            tilt = np.arccos(cos_tilt)
            if tilt > self.max_tilt_rad:
                # Scale down the lateral components of thrust direction
                scale = np.sin(self.max_tilt_rad) / np.sin(tilt)
                thrust_dir_des_I[1:] *= scale
                thrust_dir_des_I[0] = np.cos(self.max_tilt_rad)
                thrust_dir_des_I = thrust_dir_des_I / np.linalg.norm(thrust_dir_des_I)
                q_des = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I)

            self.last_q_des = q_des.copy()

            # Desired angular rate: zero (upright)
            omega_des = np.array([0.0, 0.0, 0.0])

            # Reference for inner loop
            ref_point = type('obj', (object,), {
                'r_I': r_ref,
                'v_I': v_ref,
                'q_IB': q_ref,
                'omega_B': omega_ref,
                'thrust': np.linalg.norm(thrust_accel_des_I) * mass_curr,
                'gimbal': np.zeros(3),
                'mass': mass_curr,
                'C_IB': lambda: quat_to_dcm(q_ref)
            })()

            # Skip to inner loop
            thrust_accel_des_mag = np.linalg.norm(thrust_accel_des_I)
            if thrust_accel_des_mag > 1e-3:
                thrust_dir_des_I = thrust_accel_des_I / thrust_accel_des_mag
            else:
                thrust_dir_des_I = np.array([1.0, 0.0, 0.0])
        else:
            # --- NORMAL MODE: Full PID outer loop ---
            ref_point = self.reference_trajectory.interpolate(current_time)

            # Error state (6): [r_err, v_err]
            r_err = nav_state[IDX_POS] - ref_point.r_I
            v_err = nav_state[IDX_VEL] - ref_point.v_I

            # Reference thrust acceleration in inertial frame
            C_IB_ref = ref_point.C_IB()
            thrust_vec_ref_I = C_IB_ref @ np.array([ref_point.thrust, 0.0, 0.0])
            thrust_accel_ref_I = thrust_vec_ref_I / ref_point.mass

            # Reference NET acceleration in inertial frame (thrust_accel + gravity)
            g_vec = np.array([-9.81, 0.0, 0.0])
            _ = thrust_accel_ref_I + g_vec

            # Anti-windup detection: check if thrust will be clipped or q_des tilt clamp active
            # We'll compute preliminary desired accel to detect saturation
            # First, compute correction without integral to check thrust saturation
            # Use separate gains for vertical (x=0) and horizontal (y=1, z=2)
            a_corr_no_int = np.array([
                -self.Kp_vert * r_err[0] - self.Kd_vert * v_err[0],  # vertical
                -self.Kp_horiz * r_err[1] - self.Kv_horiz * v_err[1],  # horizontal y
                -self.Kp_horiz * r_err[2] - self.Kv_horiz * v_err[2],  # horizontal z
            ])

            # Transform to reference body frame for thrust magnitude check
            C_BI_ref = ref_point.C_IB().T  # Inertial to body
            a_cmd_B_pre = C_BI_ref @ a_corr_no_int
            thrust_accel_ref_B = C_BI_ref @ thrust_accel_ref_I
            thrust_accel_des_B_pre = thrust_accel_ref_B + a_cmd_B_pre

            min_accel = self.vehicle.thrust_min / mass_curr
            max_accel = self.vehicle.thrust_max / mass_curr
            accel_mag_pre = np.linalg.norm(thrust_accel_des_B_pre)
            thrust_clipped = (accel_mag_pre > max_accel + 1e-6) or (accel_mag_pre < min_accel - 1e-6)

            # Check if q_des tilt clamp would be active (preview without integral)
            thrust_accel_des_I_pre = thrust_accel_ref_I + C_IB_ref @ a_cmd_B_pre
            thrust_accel_des_mag_pre = np.linalg.norm(thrust_accel_des_I_pre)
            if thrust_accel_des_mag_pre > 1e-3:
                thrust_dir_des_I_pre = thrust_accel_des_I_pre / thrust_accel_des_mag_pre
            else:
                thrust_dir_des_I_pre = np.array([1.0, 0.0, 0.0])
            q_des_pre = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I_pre)
            C_des_pre = quat_to_dcm(q_des_pre)
            x_body_I_pre = C_des_pre[:, 0]
            cos_tilt_pre = np.clip(x_body_I_pre[0], -1.0, 1.0)
            tilt_pre = np.arccos(cos_tilt_pre)
            tilt_clamped = tilt_pre > self.max_tilt_rad

            # Thrust command saturation detection for conditional integration (vertical)
            # Compute preliminary vertical thrust command
            thrust_accel_vert_pre = thrust_accel_ref_I[0] + (C_IB_ref @ a_corr_no_int)[0]
            thrust_cmd_pre = (
                (thrust_accel_vert_pre * mass_curr - self.vehicle.thrust_min)
                / (self.vehicle.thrust_max - self.vehicle.thrust_min)
            )
            thrust_saturated = (thrust_cmd_pre <= 0.0 + 1e-6) or (
                thrust_cmd_pre >= 1.0 - 1e-6
            )

            # Anti-windup: don't integrate if thrust clipped OR q_des tilt clamp active
            # Conditional integration: freeze vertical integrator while throttle command saturated at 0 or 1
            if not (thrust_clipped or tilt_clamped or thrust_saturated):
                self.integral_pos_err[0] += r_err[0] * self.dt  # vertical position integral
            if not (thrust_clipped or tilt_clamped):
                self.integral_pos_err[1:3] += r_err[1:3] * self.dt  # horizontal position integral

            # Clamp integral term contribution per axis
            # Vertical: |Ki_v * ∫e| <= 3.0 m/s^2
            # Horizontal: |Ki_h * ∫e| <= 1.0 m/s^2
            vert_contrib = self.Ki_vert * self.integral_pos_err[0]
            if abs(vert_contrib) > self.integral_clamp_vert:
                self.integral_pos_err[0] = (
                    np.sign(vert_contrib) * self.integral_clamp_vert / self.Ki_vert
                )
            for i in range(1, 3):
                horiz_contrib = self.Ki_horiz * self.integral_pos_err[i]
                if abs(horiz_contrib) > self.integral_clamp_horiz:
                    self.integral_pos_err[i] = (
                        np.sign(horiz_contrib) * self.integral_clamp_horiz / self.Ki_horiz
                    )

            # Full PID correction with integral (separate gains for vertical/horizontal)
            a_cmd_correction = np.array([
                -self.Kp_vert * r_err[0] - self.Kd_vert * v_err[0]
                - self.Ki_vert * self.integral_pos_err[0],
                -self.Kp_horiz * r_err[1] - self.Kv_horiz * v_err[1]
                - self.Ki_horiz * self.integral_pos_err[1],
                -self.Kp_horiz * r_err[2] - self.Kv_horiz * v_err[2]
                - self.Ki_horiz * self.integral_pos_err[2],
            ])

            # Transform correction to reference body frame for anti-windup
            a_cmd_B_ref = C_BI_ref @ a_cmd_correction

            # Desired thrust acceleration in body frame = reference + correction
            thrust_accel_des_B = thrust_accel_ref_B + a_cmd_B_ref

            # Clip thrust acceleration magnitude to [min_thrust/mass, max_thrust/mass]
            accel_mag = np.linalg.norm(thrust_accel_des_B)
            if accel_mag < min_accel:
                thrust_accel_des_B = thrust_accel_des_B * (min_accel / (accel_mag + 1e-12))
            elif accel_mag > max_accel:
                thrust_accel_des_B = thrust_accel_des_B * (max_accel / accel_mag)

            # Convert back to thrust acceleration in inertial frame
            thrust_accel_des_I = C_IB_ref @ thrust_accel_des_B

            # Compute outer loop correction (desired - reference)
            a_cmd_correction = thrust_accel_des_I - thrust_accel_ref_I

            # Apply correction to get desired thrust acceleration
            thrust_accel_des_I = thrust_accel_ref_I + a_cmd_correction

            # Desired NET acceleration (for reference) - unused, computed for clarity
            _ = thrust_accel_des_I + g_vec

            # --- INNER LOOP: q_des Tracking ---
            thrust_accel_des_mag = np.linalg.norm(thrust_accel_des_I)

            if thrust_accel_des_mag > 1e-3:
                thrust_dir_des_I = thrust_accel_des_I / thrust_accel_des_mag
            else:
                thrust_dir_des_I = np.array([1.0, 0.0, 0.0])  # Default: vertical up

            # Desired attitude: body x-axis aligns with desired thrust direction
            q_des = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I)

            # Clamp q_des tilt to guidance max_tilt_deg
            C_des = quat_to_dcm(q_des)
            x_body_I = C_des[:, 0]  # Body x-axis in inertial frame
            cos_tilt = np.clip(x_body_I[0], -1.0, 1.0)  # cos(tilt) = body-x dot up
            tilt = np.arccos(cos_tilt)
            if tilt > self.max_tilt_rad:
                # Scale down the lateral components of thrust direction
                scale = np.sin(self.max_tilt_rad) / np.sin(tilt)
                thrust_dir_des_I[1:] *= scale
                thrust_dir_des_I[0] = np.cos(self.max_tilt_rad)
                thrust_dir_des_I = thrust_dir_des_I / np.linalg.norm(thrust_dir_des_I)
                q_des = quat_between_vectors(np.array([1.0, 0.0, 0.0]), thrust_dir_des_I)

            self.last_q_des = q_des.copy()

            # Desired angular rate: ZERO (pure rate damping)
            omega_des = np.array([0.0, 0.0, 0.0])

        # Current state
        q_curr = nav_state[IDX_QUAT]
        omega_curr = nav_state[IDX_OMEGA]

        if self.config.tilt_only_attitude:
            q_des = tilt_only_q_des(q_curr, quat_to_dcm(q_des)[:, 0])
            self.last_q_des = q_des.copy()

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

        # Compute inner-loop gains per-call from current mass/inertia
        # mass_curr already defined earlier for outer loop
        J = compute_inertia(mass_curr, self.vehicle.mass_wet, self.vehicle.mass_dry,
                            np.array(self.vehicle.inertia_wet), np.array(self.vehicle.inertia_dry))
        moment_arm = -self.engine_offset[0]  # 10 m
        # Use ACTUAL vehicle mass for thrust magnitude from desired acceleration
        thrust_mag_des = np.linalg.norm(thrust_accel_des_I) * mass_curr
        thrust_mag_des = np.clip(thrust_mag_des, self.vehicle.thrust_min, self.vehicle.thrust_max)
        T_cmd = thrust_mag_des

        # Effective angular acceleration per gimbal radian: a_eff = moment_arm * T / J
        a_eff_pitch = moment_arm * T_cmd / J[1]  # J_y (pitch)
        a_eff_yaw = moment_arm * T_cmd / J[2]    # J_z (yaw)

        # Gains to achieve target omega_inner, zeta_inner
        Kp_pitch = self.omega_inner ** 2 / a_eff_pitch
        Kd_pitch = 2.0 * self.zeta_inner * self.omega_inner / a_eff_pitch
        Kp_yaw = self.omega_inner ** 2 / a_eff_yaw
        Kd_yaw = 2.0 * self.zeta_inner * self.omega_inner / a_eff_yaw

        # Feedforward gimbal: ZERO for q_des tracking architecture
        gimbal_ff_x = 0.0
        gimbal_ff_y = 0.0

        # Feedback gimbal: PD on attitude error vs q_des
        # Gimbal mapping (engine at [-10,0,0] in FRD body frame):
        #   T_body ≈ [T, T*δx, T*δy] for small angles (δx=gimbal_x, δy=gimbal_y)
        #   M = r × T = [0, +10*T*δy, -10*T*δx]
        #   → δy (gimbal_y, index 1) controls pitch (My): +δy → +My (pitch UP)
        #   → δx (gimbal_x, index 0) controls yaw (Mz): +δx → -Mz (yaw LEFT)
        gimbal_fb_y_raw = (
            +Kp_pitch * att_err_body[1]
            + Kd_pitch * (blend * omega_err_body[1] - (1.0 - blend) * omega_curr[1])
        )
        gimbal_fb_x_raw = (
            -Kp_yaw * att_err_body[2]
            - Kd_yaw * (blend * omega_err_body[2] - (1.0 - blend) * omega_curr[2])
        )

        # Anti-windup: limit feedback to full gimbal authority
        gimbal_fb_max = np.radians(self.vehicle.gimbal_max_deg)
        gimbal_fb_x = np.clip(gimbal_fb_x_raw, -gimbal_fb_max, gimbal_fb_max)
        gimbal_fb_y = np.clip(gimbal_fb_y_raw, -gimbal_fb_max, gimbal_fb_max)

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
        if terminal_mode:
            # Terminal mode: thrust = m * (g + k_v * (v_td - v_up) + k_iv * ∫(v_td - v_up)) / cos(tilt)
            # v_up is the vertical velocity component in inertial frame (positive up)
            v_up = nav_state[IDX_VEL][0]
            q_curr = nav_state[IDX_QUAT]
            C_IB_curr = quat_to_dcm(q_curr)
            x_body_I = C_IB_curr[:, 0]  # Body x-axis in inertial frame
            cos_tilt = x_body_I[0]  # cos(tilt) = body-x dot up
            cos_tilt = max(cos_tilt, 0.1)  # Prevent division by zero near 90 deg

            # Vertical velocity error
            v_err_vert = self.v_td - v_up  # v_td is negative (down), v_up positive (up)
            # integral_pos_err[0] stores vertical velocity integral (updated in outer loop)

            # Thrust acceleration needed: g + k_v * v_err_vert + k_iv * ∫v_err_vert
            thrust_accel_needed = 9.81 + self.k_v * v_err_vert + self.k_iv * self.integral_pos_err[0]
            thrust_accel_needed = max(thrust_accel_needed, 0.0)

            # Account for tilt: thrust vector magnitude = m * a_needed / cos(tilt)
            thrust_mag_des = mass_curr * thrust_accel_needed / cos_tilt
            thrust_mag_des = np.clip(thrust_mag_des, self.vehicle.thrust_min, self.vehicle.thrust_max)
        else:
            # Normal mode: thrust from desired acceleration
            thrust_mag_des = np.linalg.norm(thrust_accel_des_I) * mass_curr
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
            logger.debug(
                "t=%.1f: q_des=%s, q_curr=%s, att_err_body=%.2f, omega_err_body=%.2f, "
                "gimbal_fb=[%.1f,%.1f]deg, gimbal_ff=[%.1f,%.1f]deg, "
                "gimbal_ref=[%.1f,%.1f]deg, tilt=%.1fdeg, thrust=%.0f",
                current_time, q_des, q_curr, np.degrees(att_err_body), np.degrees(omega_err_body),
                np.degrees(gimbal_fb_x), np.degrees(gimbal_fb_y),
                np.degrees(gimbal_ff_x), np.degrees(gimbal_ff_y),
                np.degrees(gimbal_ref_x), np.degrees(gimbal_ref_y),
                tilt, thrust_mag_des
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


def tilt_only_q_des(q_curr: np.ndarray, d_I: np.ndarray) -> np.ndarray:
    """Desired attitude that points body x along d_I while keeping the current roll.

    With d_B = C_IB(q_curr)^T d_I (desired thrust direction in body axes) and q_min the minimal rotation
    taking e1 to d_B (its axis is perpendicular to e1):

        q_des = q_curr (x) q_min(e1 -> d_B)   =>   delta_theta = 2 vec(q_curr^* (x) q_des) = [0, th_y, th_z].

    The roll component of the attitude error is zero by construction, which is required for a single
    gimballed engine (no roll torque), and the pitch/yaw errors are expressed about the actual body axes.
    Body x of q_des equals d_I, so the tilt clamp applied to d_I beforehand is unchanged.
    """
    C_IB = quat_to_dcm(q_curr)
    d_B = C_IB.T @ (d_I / np.linalg.norm(d_I))
    q_min = quat_between_vectors(np.array([1.0, 0.0, 0.0]), d_B)
    q = quat_mul(q_curr, q_min)
    return q / np.linalg.norm(q)
