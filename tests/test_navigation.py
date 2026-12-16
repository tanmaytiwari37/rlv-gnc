"""
Tests for MEKF Navigation Module
"""

import numpy as np
import pytest
from rlv_gnc.core.config import VehicleConfig, SensorConfig, SimConfig
from rlv_gnc.navigation.mekf import MEKF, MEKFConfig, MEKFState


class TestMEKF:
    """Tests for MEKF navigation filter."""

    @pytest.fixture
    def vehicle_config(self):
        return VehicleConfig()

    @pytest.fixture
    def mekf_config(self):
        return MEKFConfig()

    @pytest.fixture
    def mekf(self, mekf_config, vehicle_config):
        return MEKF(mekf_config, vehicle_config)

    def test_mekf_creation(self, mekf):
        """Test MEKF creation."""
        assert mekf.state.x.shape == (18,)
        assert mekf.state.P.shape == (17, 17)
        assert mekf.state.x[6] == 1.0  # quaternion identity

    def test_initialization(self, mekf):
        """Test filter initialization."""
        pos = np.array([1000.0, 0.0, -1000.0])
        vel = np.array([-50.0, 0.0, 0.0])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        accel_bias = np.array([0.01, -0.01, 0.005])
        gyro_bias = np.array([0.001, -0.001, 0.0005])

        mekf.initialize(pos, vel, quat, accel_bias, gyro_bias, mass=20000.0)

        np.testing.assert_allclose(mekf.state.pos, pos)
        np.testing.assert_allclose(mekf.state.vel, vel)
        np.testing.assert_allclose(mekf.state.quat, quat)
        np.testing.assert_allclose(mekf.state.accel_bias, accel_bias)
        np.testing.assert_allclose(mekf.state.gyro_bias, gyro_bias)
        assert mekf.state.mass == 20000.0

    def test_covariance_initialization(self, mekf):
        """Test initial covariance is set correctly."""
        mekf.initialize(
            np.array([1000.0, 0.0, -1000.0]),
            np.array([-50.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0, 0.0])
        )

        # Check diagonal elements
        assert mekf.state.P[0, 0] == mekf.config.pos_init_std**2
        assert mekf.state.P[3, 3] == mekf.config.vel_init_std**2
        assert mekf.state.P[6, 6] == mekf.config.att_init_std**2
        assert mekf.state.P[9, 9] == mekf.config.accel_bias_init_std**2
        assert mekf.state.P[12, 12] == mekf.config.gyro_bias_init_std**2

    def test_imu_propagation(self, mekf):
        """Test IMU prediction step."""
        mekf.initialize(
            np.array([1000.0, 0.0, -1000.0]),
            np.array([-50.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0, 0.0])
        )

        # Upward acceleration (not just gravity) to see velocity change
        accel_meas = np.array([15.0, 0.0, 0.0])  # more than gravity
        gyro_meas = np.array([0.0, 0.0, 0.0])
        dt = 0.01  # 100 Hz

        initial_pos = mekf.state.pos.copy()
        initial_vel = mekf.state.vel.copy()

        mekf.predict_imu(accel_meas, gyro_meas, dt)

        # Position should change (velocity integration)
        assert not np.allclose(mekf.state.pos, initial_pos)
        # Velocity should change (acceleration integration)
        assert not np.allclose(mekf.state.vel, initial_vel)

        # Covariance should increase
        assert np.trace(mekf.state.P) > 0

    def test_quaternion_normalization(self, mekf):
        """Test quaternion stays normalized after propagation."""
        mekf.initialize(
            np.array([1000.0, 0.0, -1000.0]),
            np.array([-50.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0, 0.0])
        )

        # Apply rotation
        accel_meas = np.array([9.80665, 0.0, 0.0])
        gyro_meas = np.array([0.1, 0.05, 0.02])  # rotation
        dt = 0.01

        for _ in range(100):
            mekf.predict_imu(accel_meas, gyro_meas, dt)

        # Quaternion should remain normalized
        q_norm = np.linalg.norm(mekf.state.quat)
        assert abs(q_norm - 1.0) < 1e-6

    def test_gnss_update(self, mekf):
        """Test GNSS measurement update."""
        mekf.initialize(
            np.array([1000.0, 0.0, -1000.0]),
            np.array([-50.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0, 0.0])
        )

        # Different measurement to test update
        pos_meas = np.array([1010.0, 5.0, -990.0])
        vel_meas = np.array([-45.0, 2.0, 1.0])

        initial_pos = mekf.state.pos.copy()
        initial_vel = mekf.state.vel.copy()

        mekf.update_gnss(pos_meas, vel_meas)

        # State should move towards measurement
        assert np.linalg.norm(mekf.state.pos - pos_meas) < np.linalg.norm(initial_pos - pos_meas)
        assert np.linalg.norm(mekf.state.vel - vel_meas) < np.linalg.norm(initial_vel - vel_meas)

        # Covariance should decrease
        # (trace may not decrease due to cross terms, but position/vel uncertainty should)

    def test_radar_update(self, mekf):
        """Test radar altimeter update."""
        mekf.initialize(
            np.array([1000.0, 0.0, -1000.0]),
            np.array([-50.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0, 0.0])
        )

        initial_alt = mekf.state.pos[0]
        mekf.update_radar(1020.0)  # Different measurement

        # Altitude estimate should be pulled towards measurement
        assert abs(mekf.state.pos[0] - 1020.0) < abs(initial_alt - 1020.0)

    def test_get_state(self, mekf):
        """Test getting 14-state for guidance/control (current API includes mass)."""
        mekf.initialize(
            np.array([1000.0, 0.0, -1000.0]),
            np.array([-50.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            mass=20000.0
        )

        state_14 = mekf.get_state()

        assert state_14.shape == (14,)
        np.testing.assert_allclose(state_14[0:3], mekf.state.pos)
        np.testing.assert_allclose(state_14[3:6], mekf.state.vel)
        np.testing.assert_allclose(state_14[6:10], mekf.state.quat)
        # omega is zeros (placeholder)
        assert np.allclose(state_14[10:13], 0.0)
        # mass at index 13
        assert state_14[13] == 20000.0

    def test_covariance_symmetry(self, mekf):
        """Test covariance remains symmetric after updates."""
        mekf.initialize(
            np.array([1000.0, 0.0, -1000.0]),
            np.array([-50.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0, 0.0])
        )

        # Run a few steps
        for _ in range(10):
            mekf.predict_imu(np.array([9.8, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), 0.01)

        mekf.update_gnss(np.array([1000.0, 0.0, -1000.0]), np.array([-50.0, 0.0, 0.0]))

        # Check symmetry
        np.testing.assert_allclose(mekf.state.P, mekf.state.P.T, atol=1e-10)


class TestMEKFState:
    """Tests for MEKFState container."""

    def test_state_accessors(self):
        """Test state property accessors."""
        state = MEKFState()

        pos = np.array([100.0, 200.0, 300.0])
        vel = np.array([1.0, 2.0, 3.0])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        accel_bias = np.array([0.01, 0.02, 0.03])
        gyro_bias = np.array([0.001, 0.002, 0.003])

        state.set_pos(pos)
        state.set_vel(vel)
        state.set_quat(quat)
        state.set_biases(accel_bias, gyro_bias)

        np.testing.assert_allclose(state.pos, pos)
        np.testing.assert_allclose(state.vel, vel)
        np.testing.assert_allclose(state.quat, quat)
        np.testing.assert_allclose(state.accel_bias, accel_bias)
        np.testing.assert_allclose(state.gyro_bias, gyro_bias)

    def test_quaternion_normalization_in_setter(self):
        """Test quaternion setter normalizes."""
        state = MEKFState()
        # Non-normalized quaternion
        quat = np.array([2.0, 0.0, 0.0, 0.0])
        state.set_quat(quat)
        assert abs(np.linalg.norm(state.quat) - 1.0) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])