"""
Unit tests for RK4 integrator.
"""

import numpy as np
import pytest

from rlv_gnc.core.integrator import (
    rk4_integrate_generic,
    rk4_integrate_with_history_generic,
)


def test_rk4_constant_derivative():
    """RK4 integrates constant derivative exactly."""
    def f_const(x, u):
        return np.array([1.0, 2.0, 3.0])

    x0 = np.array([0.0, 0.0, 0.0])
    u = np.array([0.0])
    h = 0.1
    n = 10

    x_final = rk4_integrate_generic(f_const, x0, u, h, n)
    expected = np.array([1.0, 2.0, 3.0]) * (h * n)
    np.testing.assert_allclose(x_final, expected, atol=1e-10)


def test_rk4_linear_ode():
    """RK4 on dx/dt = -x (exponential decay)."""
    def f_linear(x, u):
        return -x

    x0 = np.array([1.0])
    u = np.array([0.0])
    h = 0.01
    n = 100  # t = 1.0

    x_final = rk4_integrate_generic(f_linear, x0, u, h, n)
    # Analytic: x(1) = e^(-1)
    expected = np.exp(-1.0)
    # RK4 is 4th order, error ~ h^4
    np.testing.assert_allclose(x_final[0], expected, rtol=1e-4)


def test_rk4_quaternion_renormalization():
    """Quaternion stays normalized after integration steps."""
    # Simple rotation: constant omega about z-axis
    omega = np.array([0.0, 0.0, 1.0])  # rad/s

    def f_rot(x, u):
        # x = [q0, q1, q2, q3]
        q0, q1, q2, q3 = x[0], x[1], x[2], x[3]
        # dq/dt = 0.5 * Omega(omega) * q
        # Omega = [[0, -wx, -wy, -wz],
        #          [wx, 0, wz, -wy],
        #          [wy, -wz, 0, wx],
        #          [wz, wy, -wx, 0]]
        wx, wy, wz = omega
        dq = np.array([
            -0.5 * (wx * q1 + wy * q2 + wz * q3),
            0.5 * (wx * q0 + wz * q2 - wy * q3),
            0.5 * (wy * q0 - wz * q1 + wx * q3),
            0.5 * (wz * q0 + wy * q1 - wx * q2)
        ])
        return dq

    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    u = np.array([0.0])
    h = 0.01
    n = 1000  # 10 seconds

    q_final = rk4_integrate_generic(f_rot, q0, u, h, n)

    # Check normalization
    assert abs(np.linalg.norm(q_final) - 1.0) < 1e-10

    # After 10s at 1 rad/s about z, should be ~10 rad rotation
    # q = [cos(5), 0, 0, sin(5)]
    expected_q = np.array([np.cos(5.0), 0.0, 0.0, np.sin(5.0)])
    dot = np.dot(q_final, expected_q)
    assert abs(abs(dot) - 1.0) < 1e-3


def test_rk4_integrate_with_history():
    """History output has correct shape and values."""
    def f_const(x, u):
        return np.array([1.0, 0.0])

    x0 = np.array([0.0, 0.0])
    u = np.array([0.0])
    h = 0.1
    n = 5

    history = rk4_integrate_with_history_generic(f_const, x0, u, h, n)

    assert history.shape == (n + 1, 2)
    np.testing.assert_allclose(history[0], [0.0, 0.0])
    np.testing.assert_allclose(history[-1], [0.5, 0.0], atol=1e-10)


def test_rk4_harmonic_oscillator():
    """RK4 on simple harmonic oscillator."""
    # d^2x/dt^2 = -x  ->  dx/dt = v, dv/dt = -x
    def f_ho(x, u):
        return np.array([x[1], -x[0]])

    x0 = np.array([1.0, 0.0])  # x=1, v=0
    u = np.array([0.0])
    h = 0.001
    n = int(2 * np.pi / h)  # One period

    x_final = rk4_integrate_generic(f_ho, x0, u, h, n)

    # After one period, should return to initial state
    np.testing.assert_allclose(x_final, x0, atol=1e-3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])