"""
Tests for TV-LQR Control Module
"""

import numpy as np
import pytest
from rlv_gnc.core.config import VehicleConfig, ControlConfig, SimConfig, load_config
from rlv_gnc.control.tv_lqr import (
    TVLQR,
    TVLQRConfig,
    solve_riccati_backward,
    compute_tvlqr_gains,
)
from rlv_gnc.guidance.trajectory import Trajectory, TrajectoryPoint


class TestTVLQR:
    """Tests for TV-LQR controller (current API)."""

    @pytest.fixture
    def vehicle_config(self):
        return VehicleConfig()

    @pytest.fixture
    def control_config(self):
        return ControlConfig()

    @pytest.fixture
    def sim_config(self):
        return SimConfig()

    @pytest.fixture
    def tvlqr_config(self):
        return TVLQRConfig()

    @pytest.fixture
    def tvlqr(self, tvlqr_config, vehicle_config, control_config, sim_config):
        return TVLQR(tvlqr_config, vehicle_config, control_config, sim_config)

    def test_tvlqr_creation(self, tvlqr):
        """Test TV-LQR creation with current API (6-state outer loop)."""
        # Current API: nx=6 (pos+vel), nu=3 (thrust accel in inertial frame)
        assert tvlqr.nx == 6
        assert tvlqr.nu == 3
        # Q is 6x6 (position 3 + velocity 3)
        assert tvlqr.Q.shape == (6, 6)
        # R is 3x3 (thrust + thrust_vec y,z)
        assert tvlqr.R.shape == (3, 3)

    def test_cost_matrices(self, tvlqr, tvlqr_config):
        """Test cost matrix construction for current API."""
        # Q should be diagonal with correct values (pos 3, vel 3)
        expected_Q = np.diag([
            tvlqr_config.Q_pos, tvlqr_config.Q_pos, tvlqr_config.Q_pos,
            tvlqr_config.Q_vel, tvlqr_config.Q_vel, tvlqr_config.Q_vel,
        ])
        np.testing.assert_allclose(tvlqr.Q, expected_Q)

        # R should be diagonal: [R_thrust, R_thrust_vec, R_thrust_vec]
        expected_R = np.diag([
            tvlqr_config.R_thrust,
            tvlqr_config.R_thrust_vec, tvlqr_config.R_thrust_vec,
        ])
        np.testing.assert_allclose(tvlqr.R, expected_R)

    def test_mrp_conversion(self, tvlqr):
        """Test MRP to/from quaternion conversion."""
        # Test small angle
        mrp = np.array([0.01, 0.02, 0.005])
        sigma_sq = np.dot(mrp, mrp)
        q0 = (1 - sigma_sq) / (1 + sigma_sq)
        qv = 2 * mrp / (1 + sigma_sq)
        q = np.array([q0, qv[0], qv[1], qv[2]])

        # Convert back
        q_norm = q / np.linalg.norm(q)
        mrp_back = q_norm[1:] / (1 + q_norm[0])
        np.testing.assert_allclose(mrp_back, mrp, rtol=1e-6)

    def test_riccati_backward(self):
        """Test discrete Riccati backward recursion."""
        # Simple scalar system: x_{k+1} = a x_k + b u_k
        # Minimize sum(x^2 + u^2)
        # Control law: u = -K x, so K > 0 for stabilization
        a = 0.9
        b = 1.0
        Q = np.array([[1.0]])
        R = np.array([[1.0]])

        A_seq = [np.array([[a]]) for _ in range(10)]
        B_seq = [np.array([[b]]) for _ in range(10)]

        gains = solve_riccati_backward(A_seq, B_seq, Q, R)

        assert len(gains) == 10
        for K in gains:
            assert K.shape == (1, 1)
            # K should be positive (control is u = -K x)
            assert K[0, 0] > 0

    def test_linearize_outer_dynamics(self, tvlqr):
        """Test outer loop dynamics linearization around a reference point."""
        # Create a reference point
        ref_point = TrajectoryPoint(
            t=0.0,
            r_I=np.array([1000.0, 0.0, -1000.0]),
            v_I=np.array([-50.0, 0.0, 0.0]),
            q_IB=np.array([1.0, 0.0, 0.0, 0.0]),
            omega_B=np.zeros(3),
            thrust=500000.0,
            gimbal=np.zeros(3),
            mass=20000.0,
        )

        Ad, Bd = tvlqr.linearize_outer_dynamics(ref_point, tvlqr.vehicle)

        # Outer loop: 6 states (pos+vel), 3 controls (thrust accel)
        assert Ad.shape == (6, 6)
        assert Bd.shape == (6, 3)

        # Check A matrix structure: position derivatives depend on velocity
        # Ad = I + dt * A_cont, where A_cont[0:3, 3:6] = I
        np.testing.assert_allclose(Ad[0:3, 3:6], tvlqr.dt * np.eye(3), atol=1e-6)
        # Velocity derivatives don't depend on position in simple model
        np.testing.assert_allclose(Ad[3:6, 0:3], np.zeros((3, 3)), atol=1e-6)


class TestTrajectory:
    """Test trajectory handling for TV-LQR."""

    @pytest.fixture
    def vehicle_config(self):
        from rlv_gnc.core.config import VehicleConfig
        return VehicleConfig()

    @pytest.fixture
    def control_config(self):
        from rlv_gnc.core.config import ControlConfig
        return ControlConfig()

    @pytest.fixture
    def sim_config(self):
        from rlv_gnc.core.config import SimConfig
        return SimConfig()

    def test_trajectory_creation(self, vehicle_config, control_config, sim_config):
        """Test creating a simple trajectory."""
        N = 10
        time = np.linspace(0, 20, N)
        position = np.zeros((3, N))
        velocity = np.zeros((3, N))
        quaternion = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1)).T
        omega = np.zeros((3, N))
        thrust = np.ones(N) * 500000.0
        gimbal = np.zeros((3, N))
        mass = np.linspace(20000.0, 15000.0, N)

        traj = Trajectory(time, position, velocity, quaternion, omega, thrust, gimbal, mass)

        assert len(traj) == N

        # Test interpolation
        point = traj.interpolate(10.0)
        assert point.t == 10.0
        assert point.mass == 17500.0

    def test_compute_gains(self, vehicle_config, control_config, sim_config):
        """Test computing TV-LQR gains for a trajectory (current API)."""
        from rlv_gnc.control.tv_lqr import TVLQRConfig, compute_tvlqr_gains

        # Create a simple vertical descent trajectory
        N = 20
        time = np.linspace(0, 30, N)
        position = np.zeros((3, N))
        position[0, :] = np.linspace(1000, 0, N)  # altitude
        velocity = np.zeros((3, N))
        velocity[0, :] = -30.0  # constant descent rate
        quaternion = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1)).T
        omega = np.zeros((3, N))
        thrust = np.ones(N) * 500000.0
        gimbal = np.zeros((3, N))
        mass = np.linspace(20000.0, 15000.0, N)

        traj = Trajectory(time, position, velocity, quaternion, omega, thrust, gimbal, mass)

        tvlqr_config = TVLQRConfig()
        gains = compute_tvlqr_gains(traj, vehicle_config, tvlqr_config, control_config, sim_config)

        # Gains are computed at control rate (50 Hz) over trajectory duration
        # Trajectory is 30s, control_rate=50Hz -> ~1500 gains
        expected_num_gains = int(traj.time[-1] * tvlqr_config.control_rate)
        assert len(gains) == expected_num_gains
        # Each gain is 3x6 (nu x nx for outer loop)
        for K in gains:
            assert K.shape == (3, 6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])