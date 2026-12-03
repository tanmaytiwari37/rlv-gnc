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


def rk4_integrate_with_history_generic(f, x0: np.ndarray, u: np.ndarray, h: float, n_steps: int) -> np.ndarray:
    """Integrate and return full trajectory history - generic Python version."""
    state_dim = x0.shape[0]
    history = np.empty((n_steps + 1, state_dim))
    history[0] = x0
    x = x0.copy()
    for i in range(n_steps):
        x = rk4_step_generic(f, x, u, h)
        history[i + 1] = x
    return history


# Numba-specific: 6-DOF dynamics RK4 step (for production use)
# This will be implemented in dynamics/rigid_body_6dof.py with the actual ODE
# and imported here to avoid circular imports.