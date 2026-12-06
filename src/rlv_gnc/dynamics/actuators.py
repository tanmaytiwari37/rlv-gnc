"""
Actuator Models for RLV

Engine thrust dynamics, gimbal dynamics, and throttle dynamics.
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

from ..core.config import VehicleConfig


@nb.njit(cache=True, fastmath=False)
def throttle_dynamics(thrust_cmd: float, thrust_prev: float,
                       thrust_max: float, thrust_min: float,
                       dt: float, tau_throttle: float = 0.1) -> float:
    """
    First-order throttle dynamics.

    Args:
        thrust_cmd: Commanded thrust fraction [0, 1]
        thrust_prev: Previous actual thrust [N]
        thrust_max: Maximum thrust [N]
        thrust_min: Minimum thrust [N]
        dt: Time step [s]
        tau_throttle: Throttle time constant [s]

    Returns:
        Actual thrust [N]
    """
    # Clamp command
    thrust_cmd = max(0.0, min(1.0, thrust_cmd))

    # Map to thrust range
    thrust_target = thrust_min + thrust_cmd * (thrust_max - thrust_min)

    # First-order lag
    alpha = dt / (tau_throttle + dt)
    thrust_actual = thrust_prev + alpha * (thrust_target - thrust_prev)

    # Clamp to limits
    return max(thrust_min, min(thrust_max, thrust_actual))


@nb.njit(cache=True, fastmath=False)
def gimbal_dynamics(gimbal_cmd: np.ndarray, gimbal_prev: np.ndarray,
                     gimbal_max: float, gimbal_rate_max: float,
                     gimbal_tau: float, dt: float) -> np.ndarray:
    """
    Gimbal dynamics with rate limiting and first-order lag.

    Args:
        gimbal_cmd: Commanded gimbal angles [rad] (3,)
        gimbal_prev: Previous actual gimbal angles [rad] (3,)
        gimbal_max: Maximum gimbal angle [rad]
        gimbal_rate_max: Maximum gimbal rate [rad/s]
        gimbal_tau: Gimbal first-order time constant [s]
        dt: Time step [s]

    Returns:
        Actual gimbal angles [rad] (3,)
    """
    gimbal_actual = np.empty(3)

    for i in range(3):
        # Clamp command to authority
        cmd = gimbal_cmd[i]
        if cmd > gimbal_max:
            cmd = gimbal_max
        elif cmd < -gimbal_max:
            cmd = -gimbal_max

        # First-order rate from current position to commanded position
        rate = (cmd - gimbal_prev[i]) / gimbal_tau

        # Rate limit the slew rate
        if rate > gimbal_rate_max:
            rate = gimbal_rate_max
        elif rate < -gimbal_rate_max:
            rate = -gimbal_rate_max

        # Integrate rate to get new position, clamp to authority
        gimbal_actual[i] = gimbal_prev[i] + rate * dt
        if gimbal_actual[i] > gimbal_max:
            gimbal_actual[i] = gimbal_max
        elif gimbal_actual[i] < -gimbal_max:
            gimbal_actual[i] = -gimbal_max

    return gimbal_actual


@nb.njit(cache=True, fastmath=False)
def engine_thrust(thrust_cmd: float, thrust_prev: float,
                   thrust_max: float, thrust_min: float,
                   dt: float, tau_throttle: float = 0.1) -> float:
    """Alias for throttle_dynamics for clarity."""
    return throttle_dynamics(thrust_cmd, thrust_prev, thrust_max, thrust_min, dt, tau_throttle)


class ActuatorModel:
    """
    Combined actuator model for engine and gimbal.

    Handles:
    - Throttle first-order dynamics
    - Gimbal rate limiting + first-order dynamics
    - Thrust/gimbal limits
    """

    def __init__(self, config: VehicleConfig):
        self.thrust_max = config.thrust_max
        self.thrust_min = config.thrust_min
        self.gimbal_max = np.radians(config.gimbal_max_deg)
        self.gimbal_rate_max = np.radians(config.gimbal_rate_max_deg_s)
        self.gimbal_tau = config.gimbal_tau
        self.tau_throttle = 0.1  # Default throttle time constant [s]

        # State
        self.thrust_actual = config.thrust_min
        self.gimbal_actual = np.zeros(3)

    def reset(self, thrust_init: float = None, gimbal_init: np.ndarray = None):
        """Reset actuator state."""
        self.thrust_actual = thrust_init if thrust_init is not None else self.thrust_min
        self.gimbal_actual = gimbal_init if gimbal_init is not None else np.zeros(3)

    def step(self, thrust_cmd: float, gimbal_cmd: np.ndarray, dt: float) -> tuple:
        """
        Step actuator dynamics.

        Args:
            thrust_cmd: Commanded throttle fraction [0, 1]
            gimbal_cmd: Commanded gimbal angles [rad] (3,)
            dt: Time step [s]

        Returns:
            (thrust_actual, gimbal_actual)
        """
        self.thrust_actual = throttle_dynamics(
            thrust_cmd, self.thrust_actual,
            self.thrust_max, self.thrust_min,
            dt, self.tau_throttle
        )

        self.gimbal_actual = gimbal_dynamics(
            gimbal_cmd, self.gimbal_actual,
            self.gimbal_max, self.gimbal_rate_max,
            self.gimbal_tau, dt
        )

        return self.thrust_actual, self.gimbal_actual.copy()

    def get_thrust(self) -> float:
        return self.thrust_actual

    def get_gimbal(self) -> np.ndarray:
        return self.gimbal_actual.copy()


def create_actuators(config: VehicleConfig) -> ActuatorModel:
    """Factory function to create actuator model from config."""
    return ActuatorModel(config)