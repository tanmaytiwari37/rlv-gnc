"""
Numba-accelerated RK4 integrator with quaternion renormalization.

Note: Numba cannot accept Python functions as arguments in nopython mode.
The ODE function must be a Numba-jitted function with a fixed signature.
We provide a 6-DOF specific RK4 step and a generic non-Numba version for testing.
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

# Import quaternion normalization for RK4 steps

# Import numba ODE function for direct call in nopython mode
try:
    from ..dynamics.rigid_body_6dof import rigid_body_ode_numba
except ImportError:
    rigid_body_ode_numba = None


# Non-Numba generic RK4 for testing with Python callables
def rk4_step_generic(f, x: np.ndarray, u: np.ndarray, h: float) -> np.ndarray:
    """Single RK4 step for ODE dx/dt = f(x, u) - generic Python version."""
    k1 = f(x, u)
    k2 = f(x + 0.5 * h * k1, u)
    k3 = f(x + 0.5 * h * k2, u)
    k4 = f(x + h * k3, u)
    x_new = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x_new


def rk4_integrate_generic(f, x0: np.ndarray, u: np.ndarray, h: float, n_steps: int) -> np.ndarray:
    """Integrate for n_steps with fixed step size h - generic Python version."""
    x = x0.copy()
    for _ in range(n_steps):
        x = rk4_step_generic(f, x, u, h)
    return x


def rk4_integrate_with_history_generic(
    f, x0: np.ndarray, u: np.ndarray, h: float, n_steps: int
) -> np.ndarray:
    """Integrate and return full trajectory history - generic Python version."""
    state_dim = x0.shape[0]
    history = np.empty((n_steps + 1, state_dim))
    history[0] = x0
    x = x0.copy()
    for step_idx in range(n_steps):
        x = rk4_step_generic(f, x, u, h)
        history[step_idx + 1] = x
    return history


# Numba-accelerated RK4 step for 6-DOF dynamics
# This calls rigid_body_ode_numba directly (no Python function passed as argument)
if HAS_NUMBA:
    @nb.njit(cache=True, fastmath=False)
    def _rk4_step_6dof_numba(state: np.ndarray, control: np.ndarray, h: float,
                              t: float, vehicle_data: tuple, env_data: tuple,
                              rho: float, wind: np.ndarray,
                              thrust: float, gimbal: np.ndarray) -> np.ndarray:
        """
        Numba RK4 step for 6-DOF (calls rigid_body_ode_numba internally).

        Args:
            state: Current state [14] - [r_I(3), v_I(3), q(4), omega_B(3), mass(1)]
            control: Control input [4]
            h: Time step
            t: Current time
            vehicle_data: Tuple of vehicle params for numba
            env_data: Tuple of env params for numba
            rho: Atmospheric density
            wind: Wind velocity [3]
            thrust: Actual thrust
            gimbal: Actual gimbal angles [3]

        Returns:
            Next state [14]
        """
        # RK4 stages - call rigid_body_ode_numba directly
        k1 = rigid_body_ode_numba(
            state, control, t, vehicle_data, env_data, rho, wind, thrust, gimbal
        )
        k2 = rigid_body_ode_numba(
            state + 0.5 * h * k1, control, t + 0.5 * h,
            vehicle_data, env_data, rho, wind, thrust, gimbal
        )
        k3 = rigid_body_ode_numba(
            state + 0.5 * h * k2, control, t + 0.5 * h,
            vehicle_data, env_data, rho, wind, thrust, gimbal
        )
        k4 = rigid_body_ode_numba(
            state + h * k3, control, t + h,
            vehicle_data, env_data, rho, wind, thrust, gimbal
        )

        x_new = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Renormalize quaternion (indices 6:10)
        q = x_new[6:10]
        q_norm = np.sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])
        x_new[6:10] = q / q_norm

        return x_new

else:
    def _rk4_step_6dof_numba(*args, **kwargs):
        raise RuntimeError("Numba not available")


def rk4_step_6dof(ode_func, state: np.ndarray, control: np.ndarray, h: float,
                  t: float, vehicle, env, atmosphere_rho: float, wind_vel: np.ndarray,
                  thrust_actual: float, gimbal_actual: np.ndarray) -> np.ndarray:
    """
    RK4 step for 6-DOF dynamics with quaternion renormalization.

    This is the production version that uses the numba-accelerated ODE.
    Falls back to generic Python version if numba not available.
    """
    if HAS_NUMBA:
        # Pack vehicle and env data for numba
        vehicle_data = (
            vehicle.mass_wet, vehicle.mass_dry, vehicle.Isp,
            vehicle.thrust_max, vehicle.thrust_min,
            np.array(vehicle.engine_offset),
            np.array(vehicle.inertia_wet), np.array(vehicle.inertia_dry),
            vehicle.S_ref, np.array(vehicle.C_A), np.array(vehicle.cp_offset)
        )
        env_data = (env.g,)

        return _rk4_step_6dof_numba(
            state, control, h, t,
            vehicle_data, env_data,
            atmosphere_rho, wind_vel,
            thrust_actual, gimbal_actual
        )
    else:
        # Generic fallback
        def f_wrapped(x, u):
            return ode_func(x, u, t, vehicle, env, atmosphere_rho, wind_vel, thrust_actual, gimbal_actual)

        x_new = rk4_step_generic(f_wrapped, state, control, h)

        # Renormalize quaternion
        q = x_new[6:10]
        q_norm = np.linalg.norm(q)
        x_new[6:10] = q / q_norm

        return x_new


def rk4_integrate_6dof(ode_func, x0: np.ndarray, control: np.ndarray, h: float, n_steps: int,
                       vehicle, env, atmosphere_rho: float, wind_vel: np.ndarray,
                       thrust_actual: float, gimbal_actual: np.ndarray,
                       t0: float = 0.0) -> np.ndarray:
    """
    Integrate 6-DOF for n_steps with fixed step size h.

    Note: This assumes constant control, atmosphere, thrust, gimbal over the interval.
    For time-varying inputs, use the scheduler which calls rk4_step_6dof per step.
    """
    x = x0.copy()
    t = t0
    for _ in range(n_steps):
        x = rk4_step_6dof(ode_func, x, control, h, t,
                          vehicle, env, atmosphere_rho, wind_vel,
                          thrust_actual, gimbal_actual)
        t += h
    return x


def rk4_integrate_6dof_with_history(ode_func, x0: np.ndarray, control: np.ndarray, h: float, n_steps: int,
                                     vehicle, env, atmosphere_rho: float, wind_vel: np.ndarray,
                                     thrust_actual: float, gimbal_actual: np.ndarray,
                                     t0: float = 0.0) -> np.ndarray:
    """Integrate 6-DOF and return full trajectory history."""
    state_dim = x0.shape[0]
    history = np.empty((n_steps + 1, state_dim))
    history[0] = x0
    x = x0.copy()
    t = t0
    for i in range(n_steps):
        x = rk4_step_6dof(ode_func, x, control, h, t,
                          vehicle, env, atmosphere_rho, wind_vel,
                          thrust_actual, gimbal_actual)
        history[i + 1] = x
        t += h
    return history


# Export all functions
__all__ = [
    "rk4_step_generic",
    "rk4_integrate_generic",
    "rk4_integrate_with_history_generic",
    "rk4_step_6dof",
    "rk4_integrate_6dof",
    "rk4_integrate_6dof_with_history",
    "HAS_NUMBA",
]