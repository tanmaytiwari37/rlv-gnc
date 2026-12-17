"""
Trajectory Representation for Guidance

Provides classes for representing and manipulating reference trajectories.
"""

from dataclasses import dataclass

import numpy as np

from ..core.quaternion import quat_between_vectors, quat_to_dcm


@dataclass
class TrajectoryPoint:
    """Single point on a reference trajectory."""
    t: float                    # Time [s]
    r_I: np.ndarray             # Position in inertial frame [m] (3,)
    v_I: np.ndarray             # Velocity in inertial frame [m/s] (3,)
    q_IB: np.ndarray            # Quaternion I<-B (4,) scalar-first
    omega_B: np.ndarray         # Angular velocity in body frame [rad/s] (3,)
    thrust: float               # Thrust magnitude [N]
    gimbal: np.ndarray          # Gimbal angles [rad] (3,)
    mass: float                 # Vehicle mass [kg]

    def __post_init__(self):
        # Ensure arrays are correct shape
        self.r_I = np.asarray(self.r_I).reshape(3)
        self.v_I = np.asarray(self.v_I).reshape(3)
        self.q_IB = np.asarray(self.q_IB).reshape(4)
        self.omega_B = np.asarray(self.omega_B).reshape(3)
        self.gimbal = np.asarray(self.gimbal).reshape(3)

    def C_IB(self) -> np.ndarray:
        """Get DCM body to inertial."""
        return quat_to_dcm(self.q_IB)

    def thrust_vec_B(self) -> np.ndarray:
        """Thrust vector in body frame."""
        return np.array([self.thrust,
                         self.thrust * self.gimbal[0],
                         self.thrust * self.gimbal[1]])

    def thrust_vec_I(self) -> np.ndarray:
        """Thrust vector in inertial frame."""
        return self.C_IB() @ self.thrust_vec_B()


class Trajectory:
    """
    Reference trajectory for TV-LQR tracking and guidance.

    Stores discrete time samples and provides interpolation.
    """

    def __init__(self, time: np.ndarray = None,
                 position: np.ndarray = None,
                 velocity: np.ndarray = None,
                 quaternion: np.ndarray = None,
                 omega: np.ndarray = None,
                 thrust: np.ndarray = None,
                 gimbal: np.ndarray = None,
                 mass: np.ndarray = None,
                 t_f: float = None):
        """
        Initialize trajectory.

        Args:
            time: Time nodes [N] (s)
            position: Position [3, N] (m)
            velocity: Velocity [3, N] (m/s)
            quaternion: Quaternion [4, N] scalar-first
            omega: Angular velocity [3, N] (rad/s)
            thrust: Thrust magnitude [N] (scalar or [N])
            gimbal: Gimbal angles [3, N] (rad)
            mass: Mass [N] (kg)
            t_f: LCvX final time (gate time). For t >= t_f, feed-forward is pure hover (zero tilt).
        """
        if time is not None:
            self.time = np.asarray(time)
            self.N = len(self.time)
        else:
            self.time = np.array([])
            self.N = 0

        self.position = position
        self.velocity = velocity
        self.quaternion = quaternion
        self.omega = omega
        self.thrust = thrust
        self.gimbal = gimbal
        self.mass = mass
        self.t_f = t_f  # LCvX final time; after this, feed-forward is pure hover

    @classmethod
    def from_lcvx_solution(cls, result: dict) -> "Trajectory":
        """Create trajectory from LCvx 3-DOF solution (no attitude).

        Builds q_ref by FOH interpolation of thrust direction between nodes:
        - Thrust acceleration u = thrust/mass at nodes
        - Interpolate u linearly between nodes
        - q_ref = quat_between_vectors([1,0,0], u/||u||)
        - omega = 0 (pure rate damping in controller)
        """
        time_nodes = result['time_nodes']
        position = result['position']
        velocity = result['velocity']
        mass = result['mass']
        thrust_vec = result['thrust']       # (3, N_intervals) thrust vector in inertial frame
        _ = result['thrust_mag']            # (N_intervals,) thrust magnitude (unused)
        thrust_accel = result['thrust_accel']  # (3, N_intervals) thrust acceleration

        # Number of LCvX intervals (not nodes)
        N_intervals = thrust_vec.shape[1]  # = len(time_nodes) - 1

        # Use the solver's planned thrust acceleration directly (matches FOH discretization)
        u_nodes = thrust_accel  # (3, N_intervals) thrust acceleration at intervals

        # Build dense trajectory at control rate (50 Hz)
        control_rate = 50.0
        dt_c = 1.0 / control_rate
        # Exclude final node time to avoid indexing issues at boundary
        t_dense = np.arange(0, time_nodes[-1], dt_c)
        N_d = len(t_dense)

        pos_d = np.zeros((3, N_d))
        vel_d = np.zeros((3, N_d))
        mass_d = np.zeros(N_d)
        thrust_mag_d = np.zeros(N_d)
        q_ref_d = np.zeros((4, N_d))
        omega_des_d = np.zeros((3, N_d))
        gimbal_des_d = np.zeros((3, N_d))

        for i, t in enumerate(t_dense):
            # Find LCvX node interval
            idx = np.searchsorted(time_nodes, t, side='right') - 1
            # Clamp to valid interval indices [0, N_intervals-2] for interpolation
            # (need idx+1 <= N_intervals-1 for u_nodes access)
            idx = max(0, min(idx, N_intervals - 2))
            dt_node = time_nodes[idx+1] - time_nodes[idx]
            frac = (t - time_nodes[idx]) / dt_node if dt_node > 1e-9 else 0.0

            # Linear interpolation of state (FOH)
            pos_d[:, i] = position[:, idx] + frac * (position[:, idx+1] - position[:, idx])
            vel_d[:, i] = velocity[:, idx] + frac * (velocity[:, idx+1] - velocity[:, idx])
            mass_d[i] = mass[idx] + frac * (mass[idx+1] - mass[idx])

            # FOH thrust acceleration: linearly interpolate u between intervals
            # u_nodes has N_intervals columns, idx is in [0, N_intervals-2]
            u_interp = u_nodes[:, idx] + frac * (u_nodes[:, idx+1] - u_nodes[:, idx])
            u_mag = np.linalg.norm(u_interp)

            if u_mag > 1e-6:
                th_dir = u_interp / u_mag
            else:
                th_dir = np.array([1., 0., 0.])

            # Thrust magnitude at this time
            thrust_mag_d[i] = u_mag * mass_d[i]

            # q_ref from interpolated thrust direction (continuous across nodes)
            q_ref_d[:, i] = quat_between_vectors(np.array([1., 0., 0.]), th_dir)

            # omega_des = 0 (pure rate damping in controller)
            omega_des_d[:, i] = np.array([0., 0., 0.])

        # Append the final LCvX node (the gate) to the trajectory
        # This ensures interpolate(t >= t_f) returns the gate state
        t_final = time_nodes[-1]
        pos_final = position[:, -1].reshape(3, 1)
        vel_final = velocity[:, -1].reshape(3, 1)
        mass_final = np.array([mass[-1]])

        # Final thrust acceleration from last interval
        u_final = u_nodes[:, -1].reshape(3, 1)
        u_mag_final = np.linalg.norm(u_final)
        if u_mag_final > 1e-6:
            th_dir_final = u_final / u_mag_final
        else:
            th_dir_final = np.array([[1.], [0.], [0.]])
        thrust_mag_final = np.array([u_mag_final * mass[-1]])
        q_ref_final = quat_between_vectors(np.array([1., 0., 0.]), th_dir_final.ravel()).reshape(4, 1)
        omega_final = np.zeros((3, 1))
        gimbal_final = np.zeros((3, 1))

        # Concatenate final node
        t_dense = np.append(t_dense, t_final)
        pos_d = np.hstack([pos_d, pos_final])
        vel_d = np.hstack([vel_d, vel_final])
        mass_d = np.hstack([mass_d, mass_final])
        thrust_mag_d = np.hstack([thrust_mag_d, thrust_mag_final])
        q_ref_d = np.hstack([q_ref_d, q_ref_final])
        omega_des_d = np.hstack([omega_des_d, omega_final])
        gimbal_des_d = np.hstack([gimbal_des_d, gimbal_final])

        return cls(
            t_dense, pos_d, vel_d, q_ref_d, omega_des_d,
            thrust_mag_d, gimbal_des_d, mass_d, t_f=t_final
        )

    def interpolate(self, t: float) -> TrajectoryPoint:
        """Interpolate trajectory at time t.

        For t >= t_f (LCvX final time), returns gate state with zero tilt (pure hover).
        """
        if self.N == 0:
            raise ValueError("Empty trajectory")

        # For t >= t_f: return gate state with pure hover (zero tilt, cancel gravity)
        if self.t_f is not None and t >= self.t_f:
            # Gate state: position at [10, 0, 0], velocity at [-0.75, 0, 0]
            # Upright quaternion (zero tilt)
            q_hover = np.array([1.0, 0.0, 0.0, 0.0])
            # Hover thrust = mass * g (to cancel gravity)
            # Use the final mass from trajectory
            mass_final = self.mass[-1] if self.mass is not None and len(self.mass) > 0 else 1.0
            thrust_hover = mass_final * 9.81

            # Return gate state with zero tilt
            return TrajectoryPoint(
                t=t,
                r_I=np.array([10.0, 0.0, 0.0]),
                v_I=np.array([-0.75, 0.0, 0.0]),
                q_IB=q_hover,
                omega_B=np.array([0.0, 0.0, 0.0]),
                thrust=thrust_hover,
                gimbal=np.zeros(3),
                mass=mass_final
            )

        # Normal interpolation for t < t_f
        # Clamp to bounds
        t = np.clip(t, self.time[0], self.time[-1])

        # Find index: use side='right' so t == time[0] gives idx=0
        idx = np.searchsorted(self.time, t, side='right') - 1
        # Clamp to valid interpolation range [0, N-2]
        idx = np.clip(idx, 0, self.N - 2)

        # Linear interpolation
        t0, t1 = self.time[idx], self.time[idx + 1]
        alpha = (t - t0) / (t1 - t0) if t1 > t0 else 0.0

        def lerp(a, b):
            return (1 - alpha) * a + alpha * b

        r = lerp(self.position[:, idx], self.position[:, idx + 1])
        v = lerp(self.velocity[:, idx], self.velocity[:, idx + 1])
        q = self._slerp(self.quaternion[:, idx], self.quaternion[:, idx + 1], alpha)
        w = lerp(self.omega[:, idx], self.omega[:, idx + 1])
        thrust = lerp(self.thrust[idx], self.thrust[idx + 1])
        gimbal = lerp(self.gimbal[:, idx], self.gimbal[:, idx + 1])
        mass = lerp(self.mass[idx], self.mass[idx + 1])

        return TrajectoryPoint(t, r, v, q, w, thrust, gimbal, mass)

    def _slerp(self, q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
        """Spherical linear interpolation for quaternions."""
        dot = np.dot(q0, q1)
        if dot < 0:
            q1 = -q1
            dot = -dot
        if dot > 0.9995:
            # Near parallel, use linear interpolation
            return q0 + t * (q1 - q0)
        theta = np.arccos(np.clip(dot, -1.0, 1.0))
        sin_theta = np.sin(theta)
        return (np.sin((1 - t) * theta) / sin_theta) * q0 + (np.sin(t * theta) / sin_theta) * q1

    def get_point(self, idx: int) -> TrajectoryPoint:
        """Get trajectory point at index."""
        thrust_val = (
            self.thrust[idx]
            if np.isscalar(self.thrust) or self.thrust.ndim == 0
            else self.thrust[idx]
        )
        return TrajectoryPoint(
            t=self.time[idx],
            r_I=self.position[:, idx],
            v_I=self.velocity[:, idx],
            q_IB=self.quaternion[:, idx],
            omega_B=self.omega[:, idx],
            thrust=thrust_val,
            gimbal=self.gimbal[:, idx],
            mass=self.mass[idx]
        )

    def __len__(self):
        return self.N

    def __getitem__(self, idx) -> TrajectoryPoint:
        return self.get_point(idx)