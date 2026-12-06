"""
Physics consistency test: compare numba and non-numba ODE outputs.

This test ensures the numba-optimized ODE produces identical results
to the reference Python implementation for the same inputs.
"""

import numpy as np
import pytest
from rlv_gnc.dynamics.rigid_body_6dof import (
    rigid_body_ode,
    rigid_body_ode_numba,
    make_initial_state,
    IDX_POS,
    IDX_VEL,
    IDX_QUAT,
    IDX_OMEGA,
    IDX_MASS,
)
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig


def pack_vehicle_data(vehicle: VehicleConfig) -> tuple:
    """Pack VehicleConfig into tuple for numba ODE."""
    return (
        vehicle.mass_wet,
        vehicle.mass_dry,
        vehicle.Isp,
        vehicle.thrust_max,
        vehicle.thrust_min,
        np.array(vehicle.engine_offset),
        np.array(vehicle.inertia_wet),
        np.array(vehicle.inertia_dry),
        vehicle.S_ref,
        np.array(vehicle.C_A),
        np.array(vehicle.cp_offset),
    )


def pack_env_data(env: EnvironmentConfig) -> tuple:
    """Pack EnvironmentConfig into tuple for numba ODE."""
    return (env.g,)


def test_ode_consistency_nominal():
    """Test that numba and non-numba ODE produce identical outputs for nominal conditions."""
    vehicle = VehicleConfig()
    env = EnvironmentConfig()

    # Initial state: 1000m altitude, 100m downrange, 50 m/s down
    x0 = make_initial_state(
        altitude=1000.0,
        downrange=100.0,
        velocity=np.array([-50.0, 0.0, 0.0]),
        attitude_deg=(0.0, 5.0, 2.0),  # pitch=5deg, yaw=2deg
        omega=(0.0, 0.0, 0.0),
        mass=vehicle.mass_wet,
    )

    # Control inputs
    thrust_actual = 500000.0  # 500 kN
    gimbal_actual = np.array([np.radians(2.0), np.radians(1.0), 0.0])  # 2 deg pitch, 1 deg yaw

    # Environment
    atmosphere_rho = 1.0  # kg/m^3
    wind_vel = np.array([0.0, 0.0, 0.0])

    # Compute with non-numba ODE
    control_dummy = np.array([0.5, 0.02, 0.01, 0.0])  # not used directly
    xdot_ref = rigid_body_ode(
        x0, control_dummy, 0.0,
        vehicle, env, atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    # Pack data for numba ODE
    vehicle_data = pack_vehicle_data(vehicle)
    env_data = pack_env_data(env)

    # Compute with numba ODE
    xdot_numba = rigid_body_ode_numba(
        x0, control_dummy, 0.0,
        vehicle_data, env_data,
        atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    # Compare - should be nearly identical
    np.testing.assert_allclose(xdot_numba, xdot_ref, rtol=1e-10, atol=1e-12,
                               err_msg="Numba ODE differs from reference ODE")


def test_ode_consistency_zero_gimbal():
    """Test consistency with zero gimbal (pure vertical thrust)."""
    vehicle = VehicleConfig()
    env = EnvironmentConfig()

    x0 = make_initial_state(
        altitude=1000.0,
        downrange=0.0,
        velocity=np.array([-50.0, 0.0, 0.0]),
        attitude_deg=(0.0, 0.0, 0.0),
        omega=(0.0, 0.0, 0.0),
        mass=vehicle.mass_wet,
    )

    thrust_actual = vehicle.thrust_max * 0.7
    gimbal_actual = np.zeros(3)
    atmosphere_rho = 1.2
    wind_vel = np.zeros(3)

    control_dummy = np.array([0.7, 0.0, 0.0, 0.0])

    xdot_ref = rigid_body_ode(
        x0, control_dummy, 0.0,
        vehicle, env, atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    vehicle_data = pack_vehicle_data(vehicle)
    env_data = pack_env_data(env)

    xdot_numba = rigid_body_ode_numba(
        x0, control_dummy, 0.0,
        vehicle_data, env_data,
        atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    np.testing.assert_allclose(xdot_numba, xdot_ref, rtol=1e-10, atol=1e-12)


def test_ode_consistency_with_wind():
    """Test consistency with crosswind."""
    vehicle = VehicleConfig()
    env = EnvironmentConfig()

    x0 = make_initial_state(
        altitude=500.0,
        downrange=200.0,
        velocity=np.array([-30.0, 10.0, -5.0]),
        attitude_deg=(0.0, 10.0, -5.0),
        omega=(1.0, -0.5, 0.2),
        mass=vehicle.mass_wet * 0.8,
    )

    thrust_actual = 300000.0
    gimbal_actual = np.array([np.radians(-3.0), np.radians(2.0), 0.0])
    atmosphere_rho = 1.1
    wind_vel = np.array([2.0, -3.0, 1.0])

    control_dummy = np.array([0.3, -0.03, 0.02, 0.0])

    xdot_ref = rigid_body_ode(
        x0, control_dummy, 0.0,
        vehicle, env, atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    vehicle_data = pack_vehicle_data(vehicle)
    env_data = pack_env_data(env)

    xdot_numba = rigid_body_ode_numba(
        x0, control_dummy, 0.0,
        vehicle_data, env_data,
        atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    np.testing.assert_allclose(xdot_numba, xdot_ref, rtol=1e-10, atol=1e-12)


def test_ode_consistency_near_dry_mass():
    """Test consistency near dry mass (inertia interpolation)."""
    vehicle = VehicleConfig()
    env = EnvironmentConfig()

    x0 = make_initial_state(
        altitude=100.0,
        downrange=50.0,
        velocity=np.array([-10.0, 2.0, 1.0]),
        attitude_deg=(0.0, 2.0, 1.0),
        omega=(0.0, 0.0, 0.0),
        mass=vehicle.mass_dry + 100.0,  # Near dry mass
    )

    thrust_actual = 100000.0
    gimbal_actual = np.array([np.radians(1.0), np.radians(-0.5), 0.0])
    atmosphere_rho = 1.2
    wind_vel = np.zeros(3)

    control_dummy = np.array([0.1, 0.01, -0.005, 0.0])

    xdot_ref = rigid_body_ode(
        x0, control_dummy, 0.0,
        vehicle, env, atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    vehicle_data = pack_vehicle_data(vehicle)
    env_data = pack_env_data(env)

    xdot_numba = rigid_body_ode_numba(
        x0, control_dummy, 0.0,
        vehicle_data, env_data,
        atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    np.testing.assert_allclose(xdot_numba, xdot_ref, rtol=1e-10, atol=1e-12)


def test_ode_consistency_quaternion_normalization():
    """Test that both ODEs handle non-normalized quaternion input identically."""
    vehicle = VehicleConfig()
    env = EnvironmentConfig()

    # Create state with non-normalized quaternion
    x0 = make_initial_state(
        altitude=1000.0,
        downrange=0.0,
        velocity=np.array([-50.0, 0.0, 0.0]),
        attitude_deg=(0.0, 0.0, 0.0),
        omega=(0.0, 0.0, 0.0),
        mass=vehicle.mass_wet,
    )
    # Deliberately use non-normalized quaternion
    x0[IDX_QUAT] = x0[IDX_QUAT] * 1.5

    thrust_actual = 500000.0
    gimbal_actual = np.array([0.01, -0.02, 0.0])
    atmosphere_rho = 1.0
    wind_vel = np.zeros(3)

    control_dummy = np.array([0.5, 0.01, -0.02, 0.0])

    xdot_ref = rigid_body_ode(
        x0, control_dummy, 0.0,
        vehicle, env, atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    vehicle_data = pack_vehicle_data(vehicle)
    env_data = pack_env_data(env)

    xdot_numba = rigid_body_ode_numba(
        x0, control_dummy, 0.0,
        vehicle_data, env_data,
        atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    np.testing.assert_allclose(xdot_numba, xdot_ref, rtol=1e-10, atol=1e-12)


def test_ode_consistency_zero_thrust():
    """Test consistency with zero thrust (free fall)."""
    vehicle = VehicleConfig()
    env = EnvironmentConfig()

    x0 = make_initial_state(
        altitude=1000.0,
        downrange=0.0,
        velocity=np.array([-50.0, 0.0, 0.0]),
        attitude_deg=(0.0, 10.0, 5.0),
        omega=(0.1, -0.05, 0.02),
        mass=vehicle.mass_wet,
    )

    thrust_actual = 0.0
    gimbal_actual = np.zeros(3)
    atmosphere_rho = 1.2
    wind_vel = np.zeros(3)

    control_dummy = np.array([0.0, 0.0, 0.0, 0.0])

    xdot_ref = rigid_body_ode(
        x0, control_dummy, 0.0,
        vehicle, env, atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    vehicle_data = pack_vehicle_data(vehicle)
    env_data = pack_env_data(env)

    xdot_numba = rigid_body_ode_numba(
        x0, control_dummy, 0.0,
        vehicle_data, env_data,
        atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    np.testing.assert_allclose(xdot_numba, xdot_ref, rtol=1e-10, atol=1e-12)


def test_ode_consistency_high_aoa():
    """Test consistency at high angle of attack."""
    vehicle = VehicleConfig()
    env = EnvironmentConfig()

    x0 = make_initial_state(
        altitude=500.0,
        downrange=100.0,
        velocity=np.array([-40.0, 20.0, -10.0]),
        attitude_deg=(0.0, 30.0, -20.0),  # High pitch and yaw
        omega=(2.0, 1.0, -0.5),
        mass=vehicle.mass_wet * 0.6,
    )

    thrust_actual = 800000.0
    gimbal_actual = np.array([np.radians(10.0), np.radians(-8.0), 0.0])
    atmosphere_rho = 1.1
    wind_vel = np.array([-1.0, 2.0, -0.5])

    control_dummy = np.array([0.8, 0.1, -0.08, 0.0])

    xdot_ref = rigid_body_ode(
        x0, control_dummy, 0.0,
        vehicle, env, atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    vehicle_data = pack_vehicle_data(vehicle)
    env_data = pack_env_data(env)

    xdot_numba = rigid_body_ode_numba(
        x0, control_dummy, 0.0,
        vehicle_data, env_data,
        atmosphere_rho, wind_vel,
        thrust_actual, gimbal_actual
    )

    np.testing.assert_allclose(xdot_numba, xdot_ref, rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])