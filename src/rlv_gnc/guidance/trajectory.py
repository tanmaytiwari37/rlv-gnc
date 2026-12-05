"""
Trajectory Representation for Guidance

Provides classes for representing and manipulating reference trajectories.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional
from ..core.quaternion import quat_to_dcm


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
                 mass: np.ndarray = None):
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

    @classmethod
    def from_lcvx_solution(cls, result: dict) -> "Trajectory":
        """Create trajectory from LCvx 3-DOF solution (no attitude)."""
        N = result['position'].shape[1]
        time = result['time_nodes']
        position = result['position']
        velocity = result['velocity']
        mass = result['mass']
        thrust_mag = result['thrust_mag']

        # For 3-DOF, we don't have attitude - create dummy
        quaternion = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1)).T
        omega = np.zeros((3, N))
        gimbal = np.zeros((3, N))

        return cls(time, position, velocity, quaternion, omega, thrust_mag, gimbal, mass)

    def interpolate(self, t: float) -> TrajectoryPoint:
        """Interpolate trajectory at time t."""
        if self.N == 0:
            raise ValueError("Empty trajectory")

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
        return TrajectoryPoint(
            t=self.time[idx],
            r_I=self.position[:, idx],
            v_I=self.velocity[:, idx],
            q_IB=self.quaternion[:, idx],
            omega_B=self.omega[:, idx],
            thrust=self.thrust[idx] if np.isscalar(self.thrust) or self.thrust.ndim == 0 else self.thrust[idx],
            gimbal=self.gimbal[:, idx],
            mass=self.mass[idx]
        )

    def __len__(self):
        return self.N

    def __getitem__(self, idx) -> TrajectoryPoint:
        return self.get_point(idx)