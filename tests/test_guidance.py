"""
Unit tests for 3-DOF LCvx guidance.
"""

import numpy as np
import pytest

from rlv_gnc.guidance.lcvx_3dof import (
    LCvX3DOF,
    LCvX3DOFConfig,
    solve_lcvx_3dof,
)
from rlv_gnc.guidance.scvx_6dof import (
    SCvX6DOF,
    SCvX6DOFConfig,
    solve_scvx_6dof,
)
from rlv_gnc.guidance.trajectory import Trajectory, TrajectoryPoint
from rlv_gnc.guidance.replanner import GuidanceReplanner, ReplanConfig
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, GuidanceConfig, load_config


class TestLCvX3DOF:
    """Test 3-DOF LCvx guidance solver."""

    @pytest.fixture
    def configs(self):
        """Load configs for testing."""
        vehicle = VehicleConfig(
            mass_wet=20000.0,
            mass_dry=5000.0,
            Isp=282.0,
            thrust_max=1000000.0,
            thrust_min=0.0,  # Allow zero thrust for testing
            gimbal_max_deg=15.0,
            gimbal_rate_max_deg_s=20.0,
            gimbal_tau=0.05,
            engine_offset=(-10.0, 0.0, 0.0),
            inertia_wet=(1.0e5, 4.0e6, 4.0e6),
            inertia_dry=(0.5e5, 2.0e6, 2.0e6),
            S_ref=10.0,
            C_A=(0.5, 1.2, 1.2),
            cp_offset=(2.0, 0.0, 0.0),
        )
        environment = EnvironmentConfig(
            rho0=1.225,
            H_scale=8500.0,
            g=9.80665,
            wind_mean=(0.0, 0.0, 0.0),
        )
        guidance = GuidanceConfig(
            replan_rate=0.5,
            N_nodes=30,
            N_nodes_initial=40,
            max_iters_cold=15,
            max_iters_warm=3,
            trust_region_initial=1.0,
            trust_region_min=0.01,
            virtual_control_weight=1e3,
            glide_slope_angle_deg=70.0,
            max_tilt_deg=30.0,
            max_omega_deg_s=20.0,
        )
        return vehicle, environment, guidance

    def test_lcvx_vertical_descent(self, configs):
        """Test LCvx for vertical descent from rest."""
        vehicle, environment, guidance = configs

        r0 = np.array([2000.0, 0.0, 0.0])
        v0 = np.array([0.0, 0.0, 0.0])
        m0 = 20000.0
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])
        t_go = 60.0

        lcvx_config = LCvX3DOFConfig(N_nodes=20, max_tilt_deg=45.0)
        result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                                  vehicle, environment, guidance, lcvx_config)

        assert result['success'] == True
        assert result['fuel_used'] > 0
        assert result['fuel_used'] < m0 - vehicle.mass_dry
        assert result['position'].shape == (3, 21)
        assert result['velocity'].shape == (3, 21)
        assert result['mass'].shape == (21,)
        assert result['thrust'].shape == (3, 20)

    def test_lcvx_with_downrange(self, configs):
        """Test LCvx with initial downrange and velocity."""
        vehicle, environment, guidance = configs

        r0 = np.array([1000.0, 0.0, -300.0])
        v0 = np.array([-50.0, 0.0, 0.0])
        m0 = 20000.0
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])
        t_go = 50.0

        lcvx_config = LCvX3DOFConfig(N_nodes=20, max_tilt_deg=30.0)
        result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                                  vehicle, environment, guidance, lcvx_config)

        assert result['success'] == True
        assert result['fuel_used'] > 0
        # Check final position is close to target
        final_pos = result['position'][:, -1]
        np.testing.assert_allclose(final_pos, r_target, atol=1.0)
        # Check final velocity is close to target
        final_vel = result['velocity'][:, -1]
        np.testing.assert_allclose(final_vel, v_target, atol=1.0)

    def test_lcvx_thrust_bounds(self, configs):
        """Test that thrust stays within bounds."""
        vehicle, environment, guidance = configs

        r0 = np.array([1500.0, 0.0, 0.0])
        v0 = np.array([0.0, 0.0, 0.0])
        m0 = 20000.0
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])
        t_go = 50.0

        lcvx_config = LCvX3DOFConfig(N_nodes=20, max_tilt_deg=45.0)
        result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                                  vehicle, environment, guidance, lcvx_config)

        assert result['success'] == True
        thrust_mag = result['thrust_mag']
        # Check thrust bounds
        assert np.all(thrust_mag <= vehicle.thrust_max + 1e-3)
        assert np.all(thrust_mag >= vehicle.thrust_min - 1e-3)

    def test_lcvx_mass_decreases(self, configs):
        """Test that mass decreases monotonically."""
        vehicle, environment, guidance = configs

        r0 = np.array([2000.0, 0.0, 0.0])
        v0 = np.array([0.0, 0.0, 0.0])
        m0 = 20000.0
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])
        t_go = 60.0

        lcvx_config = LCvX3DOFConfig(N_nodes=20, max_tilt_deg=45.0)
        result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                                  vehicle, environment, guidance, lcvx_config)

        assert result['success'] == True
        mass = result['mass']
        # Mass should be non-increasing
        assert np.all(np.diff(mass) <= 1e-6)
        # Final mass should be >= dry mass
        assert mass[-1] >= vehicle.mass_dry - 1e-3

    def test_lcvx_solver_class(self, configs):
        """Test LCvX3DOF class directly."""
        vehicle, environment, guidance = configs

        solver = LCvX3DOF(
            LCvX3DOFConfig(N_nodes=20, max_tilt_deg=45.0),
            vehicle, environment, guidance
        )

        r0 = np.array([2000.0, 0.0, 0.0])
        v0 = np.array([0.0, 0.0, 0.0])
        m0 = 20000.0
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])
        t_go = 50.0

        result = solver.solve(r0, v0, m0, r_target, v_target, t_go)
        assert result['success'] == True


class TestTrajectory:
    """Test trajectory representation."""

    def test_trajectory_point(self):
        """Test TrajectoryPoint creation and methods."""
        point = TrajectoryPoint(
            t=1.0,
            r_I=np.array([100.0, 0.0, 0.0]),
            v_I=np.array([-10.0, 0.0, 0.0]),
            q_IB=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_B=np.array([0.0, 0.0, 0.0]),
            thrust=500000.0,
            gimbal=np.array([0.01, 0.0, 0.0]),
            mass=18000.0,
        )

        assert point.t == 1.0
        np.testing.assert_allclose(point.r_I, [100.0, 0.0, 0.0])
        np.testing.assert_allclose(point.thrust_vec_B(), [500000.0, 5000.0, 0.0])

    def test_trajectory_creation(self):
        """Test Trajectory creation from arrays."""
        N = 10
        time = np.linspace(0, 10, N)
        position = np.zeros((3, N))
        velocity = np.zeros((3, N))
        quaternion = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1)).T
        omega = np.zeros((3, N))
        thrust = np.ones(N) * 500000.0
        gimbal = np.zeros((3, N))
        mass = np.ones(N) * 18000.0

        traj = Trajectory(time, position, velocity, quaternion, omega, thrust, gimbal, mass)
        assert len(traj) == N

        point = traj[0]
        assert isinstance(point, TrajectoryPoint)

    def test_trajectory_interpolation(self):
        """Test trajectory interpolation."""
        N = 10
        time = np.linspace(0, 10, N)
        position = np.zeros((3, N))
        position[0, :] = np.linspace(1000, 0, N)  # Altitude decreasing
        velocity = np.zeros((3, N))
        velocity[0, :] = -100.0  # Constant downward velocity
        quaternion = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1)).T
        omega = np.zeros((3, N))
        thrust = np.ones(N) * 500000.0
        gimbal = np.zeros((3, N))
        mass = np.ones(N) * 18000.0

        traj = Trajectory(time, position, velocity, quaternion, omega, thrust, gimbal, mass)

        # Interpolate at t=5
        point = traj.interpolate(5.0)
        assert abs(point.r_I[0] - 500.0) < 1.0
        assert abs(point.v_I[0] - (-100.0)) < 1.0


class TestGuidanceReplanner:
    """Test guidance replanner (current API)."""

    @pytest.fixture
    def configs(self):
        vehicle = VehicleConfig(
            mass_wet=20000.0,
            mass_dry=5000.0,
            Isp=282.0,
            thrust_max=1000000.0,
            thrust_min=0.0,
        )
        environment = EnvironmentConfig()
        guidance = GuidanceConfig()
        return vehicle, environment, guidance

    def test_replanner_creation(self, configs):
        """Test creating a replanner."""
        vehicle, environment, guidance = configs
        replan_config = ReplanConfig(replan_rate=0.5)
        replanner = GuidanceReplanner(replan_config, vehicle, environment, guidance)
        assert replanner is not None
        assert replanner.current_trajectory is None

    def test_replanner_replan(self, configs):
        """Test replanning."""
        vehicle, environment, guidance = configs
        replan_config = ReplanConfig(replan_rate=0.5)
        replanner = GuidanceReplanner(replan_config, vehicle, environment, guidance)

        # Navigation state: 2000m altitude, 300m downrange (satisfies 70° glide slope)
        # tan(70°) ≈ 2.75, so altitude/downrange > 2.75 required
        # 2000/300 ≈ 6.67 > 2.75 - OK
        # 13-state: [r_I(3), v_I(3), q_I←B(4), omega_B(3)]
        nav_state = np.zeros(13)
        nav_state[0] = 2000.0  # altitude (UEN: x=Up)
        nav_state[2] = -300.0  # downrange
        nav_state[3] = -50.0  # vertical velocity (down)
        nav_state[6] = 1.0  # Identity quaternion

        result = replanner.replan(0.0, nav_state)
        assert result['success'] is True
        assert replanner.current_trajectory is not None
        assert replanner.solve_count == 1

    def test_replanner_get_reference(self, configs):
        """Test getting reference from replanner."""
        vehicle, environment, guidance = configs
        replan_config = ReplanConfig(replan_rate=0.5)
        replanner = GuidanceReplanner(replan_config, vehicle, environment, guidance)

        nav_state = np.zeros(13)
        nav_state[0] = 2000.0
        nav_state[2] = -300.0
        nav_state[3] = -50.0
        nav_state[6] = 1.0

        replanner.replan(0.0, nav_state)
        ref = replanner.get_reference(1.0)
        assert ref is not None
        assert ref.t >= 0.0


class TestSCvX6DOF:
    """Test 6-DOF SCvx guidance solver (SCvx: planned stretch phase)."""

    @pytest.fixture
    def configs(self):
        """Load configs for testing."""
        vehicle = VehicleConfig(
            mass_wet=20000.0,
            mass_dry=5000.0,
            Isp=282.0,
            thrust_max=1000000.0,
            thrust_min=0.0,
            gimbal_max_deg=15.0,
            gimbal_rate_max_deg_s=20.0,
            gimbal_tau=0.05,
            engine_offset=(-10.0, 0.0, 0.0),
            inertia_wet=(1.0e5, 4.0e6, 4.0e6),
            inertia_dry=(0.5e5, 2.0e6, 2.0e6),
            S_ref=10.0,
            C_A=(0.5, 1.2, 1.2),
            cp_offset=(2.0, 0.0, 0.0),
        )
        environment = EnvironmentConfig(
            rho0=1.225,
            H_scale=8500.0,
            g=9.80665,
            wind_mean=(0.0, 0.0, 0.0),
        )
        guidance = GuidanceConfig(
            replan_rate=0.5,
            N_nodes=30,
            N_nodes_initial=40,
            max_iters_cold=15,
            max_iters_warm=3,
            trust_region_initial=1.0,
            trust_region_min=0.01,
            virtual_control_weight=1e3,
            glide_slope_angle_deg=70.0,
            max_tilt_deg=30.0,
            max_omega_deg_s=20.0,
        )
        return vehicle, environment, guidance

    @pytest.mark.skip(reason="SCvx: planned stretch phase")
    def test_scvx_vertical_descent(self, configs):
        """Test SCvx for vertical descent from rest."""
        vehicle, environment, guidance = configs

        r0 = np.array([2000.0, 0.0, 0.0])
        v0 = np.array([0.0, 0.0, 0.0])
        q0 = np.array([1.0, 0.0, 0.0, 0.0])
        omega0 = np.array([0.0, 0.0, 0.0])
        m0 = 20000.0
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])
        q_target = np.array([1.0, 0.0, 0.0, 0.0])
        omega_target = np.array([0.0, 0.0, 0.0])
        t_go = 40.0

        # Warm start from 3-DOF
        lcvx_result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                                       vehicle, environment, guidance)
        assert lcvx_result['success'] == True

        scvx_config = SCvX6DOFConfig(N_nodes=20, max_iters=3)
        result = solve_scvx_6dof(r0, v0, q0, omega0, m0,
                                  r_target, v_target, q_target, omega_target,
                                  t_go, vehicle, environment, guidance,
                                  config=scvx_config, lcvx_result=lcvx_result)

        assert result['success'] == True
        assert result['fuel_used'] > 0
        assert result['fuel_used'] < m0 - vehicle.mass_dry
        assert result['position'].shape == (3, 21)
        assert result['velocity'].shape == (3, 21)
        assert result['quaternion'].shape == (4, 21)
        assert result['omega'].shape == (3, 21)
        assert result['thrust'].shape == (3, 20)
        assert result['mass'].shape == (21,)
        # Check final position and velocity are close to target
        np.testing.assert_allclose(result['position'][:, -1], r_target, atol=1.0)
        np.testing.assert_allclose(result['velocity'][:, -1], v_target, atol=1.0)
        # Check thrust bounds
        assert np.all(result['thrust_mag'] <= vehicle.thrust_max + 1e-3)

    def test_scvx_with_downrange(self, configs):
        """Test SCvx with initial downrange and velocity."""
        vehicle, environment, guidance = configs

        # Use initial conditions that satisfy 70° glide slope constraint
        # tan(70°) ≈ 2.75, need altitude/downrange > 2.75
        # Using altitude=2000, downrange=300 -> ratio ≈ 6.67 > 2.75
        r0 = np.array([2000.0, 0.0, -300.0])
        v0 = np.array([-50.0, 0.0, 0.0])
        q0 = np.array([1.0, 0.0, 0.0, 0.0])
        omega0 = np.array([0.0, 0.0, 0.0])
        m0 = 20000.0
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])
        q_target = np.array([1.0, 0.0, 0.0, 0.0])
        omega_target = np.array([0.0, 0.0, 0.0])
        t_go = 40.0

        lcvx_result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                                       vehicle, environment, guidance)
        assert lcvx_result['success'] == True

        scvx_config = SCvX6DOFConfig(N_nodes=20, max_iters=3)
        result = solve_scvx_6dof(r0, v0, q0, omega0, m0,
                                  r_target, v_target, q_target, omega_target,
                                  t_go, vehicle, environment, guidance,
                                  config=scvx_config, lcvx_result=lcvx_result)

        assert result['success'] == True
        assert result['fuel_used'] > 0
        # Check final position and velocity are close to target
        np.testing.assert_allclose(result['position'][:, -1], r_target, atol=1.0)
        np.testing.assert_allclose(result['velocity'][:, -1], v_target, atol=1.0)

    def test_scvx_solver_class(self, configs):
        """Test SCvX6DOF class directly."""
        vehicle, environment, guidance = configs

        solver = SCvX6DOF(
            SCvX6DOFConfig(N_nodes=20, max_iters=3),
            vehicle, environment, guidance
        )

        r0 = np.array([2000.0, 0.0, 0.0])
        v0 = np.array([0.0, 0.0, 0.0])
        q0 = np.array([1.0, 0.0, 0.0, 0.0])
        omega0 = np.array([0.0, 0.0, 0.0])
        m0 = 20000.0
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])
        q_target = np.array([1.0, 0.0, 0.0, 0.0])
        omega_target = np.array([0.0, 0.0, 0.0])
        t_go = 50.0

        lcvx_result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                                       vehicle, environment, guidance)

        result = solver.solve(r0, v0, q0, omega0, m0,
                               r_target, v_target, q_target, omega_target,
                               t_go, lcvx_result)
        assert result['success'] == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])