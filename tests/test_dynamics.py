"""
Unit tests for 6-DOF dynamics, atmosphere, and actuators.
"""

import numpy as np
import pytest

from rlv_gnc.dynamics.rigid_body_6dof import (
    State6DOF,
    rigid_body_ode,
    rigid_body_ode_numba,
    rigid_body_ode_generic,
    make_initial_state,
    cross_product,
    skew_symmetric,
)
from rlv_gnc.dynamics.atmosphere import (
    density,
    pressure,
    winds,
    AtmosphereModel,
)
from rlv_gnc.dynamics.actuators import (
    throttle_dynamics,
    gimbal_dynamics,
    ActuatorModel,
)
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, load_config


class TestCrossProduct:
    """Test cross product utility."""

    def test_cross_basic(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        c = cross_product(a, b)
        np.testing.assert_allclose(c, [0.0, 0.0, 1.0])

    def test_cross_anti_symmetric(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        c1 = cross_product(a, b)
        c2 = cross_product(b, a)
        np.testing.assert_allclose(c1, -c2)


class TestSkewSymmetric:
    """Test skew-symmetric matrix."""

    def test_skew_properties(self):
        v = np.array([1.0, 2.0, 3.0])
        S = skew_symmetric(v)
        # S^T = -S
        np.testing.assert_allclose(S.T, -S)
        # S @ v = 0
        np.testing.assert_allclose(S @ v, 0.0)


class TestAtmosphere:
    """Test atmosphere models."""

    def test_density_sea_level(self):
        rho = density(0.0, 1.225, 8500.0)
        assert abs(rho - 1.225) < 1e-10

    def test_density_altitude(self):
        # At scale height, density should be 1/e of sea level
        rho = density(8500.0, 1.225, 8500.0)
        expected = 1.225 / np.e
        assert abs(rho - expected) < 1e-6

    def test_density_negative_altitude(self):
        # Should clamp to sea level
        rho = density(-100.0, 1.225, 8500.0)
        assert rho == 1.225

    def test_winds_constant(self):
        wind_mean = np.array([5.0, -3.0, 2.0])
        wind = winds(1000.0, wind_mean)
        np.testing.assert_allclose(wind, wind_mean)

    def test_atmosphere_model(self):
        config = EnvironmentConfig(rho0=1.225, H_scale=8500.0, g=9.80665)
        atm = AtmosphereModel(config)

        rho = atm.get_density(0.0)
        assert abs(rho - 1.225) < 1e-10

        rho = atm.get_density(8500.0)
        assert abs(rho - 1.225/np.e) < 1e-6

        wind = atm.get_wind(100.0)
        np.testing.assert_allclose(wind, [0.0, 0.0, 0.0])


class TestActuators:
    """Test actuator models."""

    def test_throttle_dynamics_steady(self):
        # At steady state with many steps, actual approaches commanded
        thrust = 500000.0
        for _ in range(1000):
            thrust = throttle_dynamics(0.5, thrust, 1e6, 0.4e6, 0.01, 0.1)
        expected = 0.4e6 + 0.5 * (1e6 - 0.4e6)
        # Should converge to target
        assert abs(thrust - expected) < 100.0

    def test_throttle_limits(self):
        # Command above 1.0 should clamp
        thrust = throttle_dynamics(1.5, 500000.0, 1e6, 0.4e6, 0.01, 0.1)
        assert thrust <= 1e6

        # Command below 0.0 should clamp
        thrust = throttle_dynamics(-0.5, 500000.0, 1e6, 0.4e6, 0.01, 0.1)
        assert thrust >= 0.4e6

    def test_gimbal_dynamics_rate_limit(self):
        gimbal_prev = np.array([0.0, 0.0, 0.0])
        gimbal_cmd = np.array([1.0, 0.0, 0.0])  # Large command
        gimbal_max = np.radians(15.0)
        gimbal_rate_max = np.radians(20.0)
        gimbal_tau = 0.05
        dt = 0.01

        gimbal_actual = gimbal_dynamics(gimbal_cmd, gimbal_prev, gimbal_max,
                                        gimbal_rate_max, gimbal_tau, dt)

        # Rate limited: max change = rate_max * dt
        max_change = gimbal_rate_max * dt
        assert abs(gimbal_actual[0]) <= max_change + 1e-10

    def test_gimbal_dynamics_angle_limit(self):
        gimbal_prev = np.array([0.0, 0.0, 0.0])
        gimbal_cmd = np.array([10.0, 0.0, 0.0])  # Way beyond limit
        gimbal_max = np.radians(15.0)
        gimbal_rate_max = np.radians(20.0)
        gimbal_tau = 0.05
        dt = 0.01

        gimbal_actual = gimbal_dynamics(gimbal_cmd, gimbal_prev, gimbal_max,
                                        gimbal_rate_max, gimbal_tau, dt)

        assert abs(gimbal_actual[0]) <= gimbal_max + 1e-10

    def test_actuator_model_step(self):
        config = VehicleConfig(
            thrust_max=1e6,
            thrust_min=0.4e6,
            gimbal_max_deg=15.0,
            gimbal_rate_max_deg_s=20.0,
            gimbal_tau=0.05,
        )
        actuator = ActuatorModel(config)

        thrust, gimbal = actuator.step(0.5, np.array([0.01, 0.0, 0.0]), 0.01)

        assert config.thrust_min <= thrust <= config.thrust_max
        assert gimbal.shape == (3,)
        assert np.all(np.abs(gimbal) <= np.radians(config.gimbal_max_deg) + 1e-6)


class TestRigidBody6DOF:
    """Test 6-DOF rigid body dynamics."""

    @pytest.fixture
    def vehicle_config(self):
        return VehicleConfig()

    @pytest.fixture
    def env_config(self):
        return EnvironmentConfig()

    @pytest.fixture
    def initial_state(self):
        return make_initial_state(altitude=1000.0, downrange=1000.0)

    def test_initial_state_structure(self, initial_state):
        assert initial_state.shape == (14,)  # 13 states + mass
        # Position
        assert initial_state[0] == 1000.0  # altitude (UEN x=up)
        assert initial_state[2] == 1000.0  # downrange (UEN z=north, positive)
        # Quaternion should be normalized
        q = initial_state[6:10]
        assert abs(np.linalg.norm(q) - 1.0) < 1e-10
        # Mass should be default wet mass
        assert initial_state[13] > 0.0

    def test_state6dof_accessors(self, initial_state):
        state = State6DOF(initial_state)
        assert state.altitude() == 1000.0
        assert abs(state.downrange() - 1000.0) < 1e-6
        np.testing.assert_allclose(state.pos, initial_state[0:3])
        np.testing.assert_allclose(state.vel, initial_state[3:6])
        np.testing.assert_allclose(state.quat, initial_state[6:10])
        np.testing.assert_allclose(state.omega, initial_state[10:13])

    def test_tilt_angle(self, initial_state):
        state = State6DOF(initial_state)
        # Initial attitude is level (0 deg tilt)
        tilt = state.tilt_angle_deg()
        assert abs(tilt) < 1e-6

    def test_ode_hover(self, vehicle_config, env_config, initial_state):
        """Test ODE at hover condition (thrust = weight)."""
        # Create a state with zero velocity for true hover test
        state = make_initial_state(altitude=1000.0, downrange=1000.0, velocity=(0.0, 0.0, 0.0))
        mass = vehicle_config.mass_wet
        g = env_config.g
        hover_thrust = mass * g

        control = np.array([hover_thrust / vehicle_config.thrust_max, 0.0, 0.0, 0.0])
        wind_vel = np.zeros(3)

        xdot = rigid_body_ode_generic(state, control, 0.0, vehicle_config, env_config,
                                      1.225, wind_vel, hover_thrust, np.zeros(3))

        # At hover with no drag/wind, vertical acceleration should be near zero
        # (thrust balances gravity) - x is Up in UEN
        assert abs(xdot[3]) < 1.0  # ax (vertical/Up)
        assert abs(xdot[4]) < 1e-6  # ay (East)
        assert abs(xdot[5]) < 1e-6  # az (North)

    def test_ode_freefall(self, vehicle_config, env_config, initial_state):
        """Test ODE in freefall (no thrust)."""
        # Use zero initial velocity to isolate gravity
        state = make_initial_state(altitude=1000.0, downrange=1000.0, velocity=(0.0, 0.0, 0.0))
        control = np.array([0.0, 0.0, 0.0, 0.0])
        wind_vel = np.zeros(3)

        xdot = rigid_body_ode_generic(state, control, 0.0, vehicle_config, env_config,
                                      1.225, wind_vel, 0.0, np.zeros(3))

        # Acceleration should be -g in x (down/Up negative), no drag at zero velocity
        assert abs(xdot[3] + env_config.g) < 1e-6  # ax = -g
        assert abs(xdot[4]) < 1e-6  # ay
        assert abs(xdot[5]) < 1e-6  # az

    def test_ode_numba_vs_generic(self, vehicle_config, env_config, initial_state):
        """Compare numba and generic ODE outputs."""
        state = initial_state.copy()
        control = np.array([0.5, 0.01, 0.0, 0.0])
        wind_vel = np.zeros(3)
        thrust = 500000.0
        gimbal = np.array([0.01, 0.0, 0.0])

        xdot_generic = rigid_body_ode_generic(state, control, 0.0, vehicle_config, env_config,
                                              1.225, wind_vel, thrust, gimbal)

        # Pack vehicle data for numba
        vehicle_data = (
            vehicle_config.mass_wet, vehicle_config.mass_dry, vehicle_config.Isp,
            vehicle_config.thrust_max, vehicle_config.thrust_min,
            np.array(vehicle_config.engine_offset),
            np.array(vehicle_config.inertia_wet), np.array(vehicle_config.inertia_dry),
            vehicle_config.S_ref, np.array(vehicle_config.C_A), np.array(vehicle_config.cp_offset)
        )
        env_data = (env_config.g,)

        xdot_numba = rigid_body_ode_numba(state, control, 0.0, vehicle_data, env_data,
                                           1.225, wind_vel, thrust, gimbal)

        np.testing.assert_allclose(xdot_generic, xdot_numba, rtol=1e-6)


class TestIntegration:
    """Integration tests for dynamics + integrator."""

    def test_rk4_constant_velocity(self):
        from rlv_gnc.core.integrator import rk4_integrate_generic

        def f_const(x, u):
            return np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        x0 = np.zeros(13)
        u = np.zeros(4)
        h = 0.1
        n = 10

        x_final = rk4_integrate_generic(f_const, x0, u, h, n)
        assert abs(x_final[0] - 1.0) < 1e-10  # position x = 1.0 * 1.0

    def test_rk4_quaternion_normalization(self):
        from rlv_gnc.core.integrator import rk4_integrate_generic

        # Simple rotation about z-axis
        omega = np.array([0.0, 0.0, 1.0])

        def f_rot(x, u):
            q0, q1, q2, q3 = x[6], x[7], x[8], x[9]
            wx, wy, wz = omega
            dq = np.array([
                -0.5 * (wx * q1 + wy * q2 + wz * q3),
                0.5 * (wx * q0 + wz * q2 - wy * q3),
                0.5 * (wy * q0 - wz * q1 + wx * q3),
                0.5 * (wz * q0 + wy * q1 - wx * q2)
            ])
            xdot = np.zeros(13)
            xdot[6:10] = dq
            return xdot

        q0 = np.array([1.0, 0.0, 0.0, 0.0])
        state = np.zeros(13)
        state[6:10] = q0
        u = np.zeros(4)
        h = 0.01
        n = 1000

        final = rk4_integrate_generic(f_rot, state, u, h, n)
        q_final = final[6:10]

        # Check normalization preserved
        assert abs(np.linalg.norm(q_final) - 1.0) < 1e-6

        # After 10s at 1 rad/s, angle = 10 rad
        expected_q = np.array([np.cos(5.0), 0.0, 0.0, np.sin(5.0)])
        dot = np.dot(q_final, expected_q)
        assert abs(abs(dot) - 1.0) < 1e-3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])