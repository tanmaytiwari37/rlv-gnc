"""
Sensor models for MEKF navigation filter.

Provides IMU, GNSS, and Radar altimeter sensor models with configurable noise
and bias characteristics. Uses numpy's seeded Generator for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import PCG64, Generator

from ..core.config import SensorConfig


@dataclass
class IMUMeasurement:
    """IMU measurement at a single timestep."""
    t: float                    # Time [s]
    accel: np.ndarray           # Specific force in body frame [m/s^2] (3,)
    gyro: np.ndarray            # Angular velocity in body frame [rad/s] (3,)


@dataclass
class GNSSMeasurement:
    """GNSS measurement at a single timestep."""
    t: float                    # Time [s]
    pos: np.ndarray             # Position in inertial frame (UEN) [m] (3,)
    vel: np.ndarray             # Velocity in inertial frame (UEN) [m/s] (3,)


@dataclass
class RadarMeasurement:
    """Radar altimeter measurement at a single timestep."""
    t: float                    # Time [s]
    altitude: float             # Altitude above ground [m]


class SensorSuite:
    """
    Sensor suite with IMU, GNSS, and Radar models.

    Uses a seeded numpy Generator for reproducible noise and bias generation.
    """

    def __init__(self, config: SensorConfig, seed: int | None = None):
        """
        Initialize sensor suite.

        Args:
            config: SensorConfig with noise/bias specifications
            seed: Random seed for reproducibility (None = non-deterministic)
        """
        self.config = config
        self.rng = Generator(PCG64(seed)) if seed is not None else Generator(PCG64())

        # Sensor rates and time steps
        # ACTUAL IMU runs at plant rate (500 Hz = 0.002s) - use this for everything
        self.dt_imu = 0.002  # 500 Hz - actual IMU rate
        self.dt_gnss = 1.0 / config.gnss_rate
        self.dt_radar = 1.0 / config.radar_rate

        # Noise standard deviations (per sample) - use ACTUAL IMU dt (plant rate)
        # sigma_discrete = N / sqrt(dt) for noise densities
        self.accel_noise_std = config.accel_noise / np.sqrt(self.dt_imu)
        self.gyro_noise_std = config.gyro_noise / np.sqrt(self.dt_imu)

        # Bias random walk: bias_dot = n_bias, so bias_std = bias_rw * sqrt(dt)
        self.accel_bias_rw_std = config.accel_bias_rw * np.sqrt(self.dt_imu)
        self.gyro_bias_rw_std = config.gyro_bias_rw * np.sqrt(self.dt_imu)

        # Print dt_imu and sigmas for verification
        print(f"[SensorSuite] dt_imu={self.dt_imu:.6f} (500 Hz plant rate)")
        print(
            f"[SensorSuite] accel_noise_std={self.accel_noise_std:.6f}, "
            f"gyro_noise_std={self.gyro_noise_std:.6f}"
        )
        print(
            f"[SensorSuite] accel_bias_rw_std={self.accel_bias_rw_std:.6e}, "
            f"gyro_bias_rw_std={self.gyro_bias_rw_std:.6e}"
        )

        # GNSS noise
        self.gnss_pos_noise_std = config.gnss_pos_noise
        self.gnss_vel_noise_std = config.gnss_vel_noise

        # Radar noise
        self.radar_noise_std = config.radar_noise

        # Internal bias states (initialized to zero)
        self._accel_bias = np.zeros(3)
        self._gyro_bias = np.zeros(3)

        # Next measurement times
        self._next_imu_t = 0.0
        self._next_gnss_t = 0.0
        self._next_radar_t = 0.0

    def reset(self, seed: int | None = None) -> None:
        """Reset sensor suite with optional new seed."""
        if seed is not None:
            self.rng = Generator(PCG64(seed))
        self._accel_bias = np.zeros(3)
        self._gyro_bias = np.zeros(3)
        self._next_imu_t = 0.0
        self._next_gnss_t = 0.0
        self._next_radar_t = 0.0

    def step_imu(self, t: float, true_accel_B: np.ndarray, true_omega_B: np.ndarray,
                 gravity_I: np.ndarray, C_IB: np.ndarray) -> IMUMeasurement | None:
        """
        Generate IMU measurement at time t if measurement is due.

        IMU measures specific force: a_meas = a_true - g (in body frame)
        In body frame: f_B = C_BI * (a_I - g_I) + bias_a + noise_a
        gyro measures: omega_meas = omega_true + bias_g + noise_g

        Args:
            t: Current time [s]
            true_accel_B: True acceleration in body frame [m/s^2] (3,)
            true_omega_B: True angular velocity in body frame [rad/s] (3,)
            gravity_I: Gravity vector in inertial frame [m/s^2] (3,)
            C_IB: DCM from body to inertial (3,3)

        Returns:
            IMUMeasurement if measurement is due, None otherwise
        """
        if t + 1e-12 < self._next_imu_t:
            return None

        # Propagate biases (random walk) at IMU rate dt
        self._accel_bias += self.rng.normal(0, self.accel_bias_rw_std, 3)
        self._gyro_bias += self.rng.normal(0, self.gyro_bias_rw_std, 3)

        # Specific force in body frame: f_B = a_B - C_BI * g_I
        C_BI = C_IB.T
        gravity_B = C_BI @ gravity_I
        specific_force_B = true_accel_B - gravity_B

        # Add bias and noise
        accel_meas = specific_force_B + self._accel_bias + \
                     self.rng.normal(0, self.accel_noise_std, 3)
        gyro_meas = true_omega_B + self._gyro_bias + \
                    self.rng.normal(0, self.gyro_noise_std, 3)

        self._next_imu_t += self.dt_imu

        return IMUMeasurement(t=t, accel=accel_meas, gyro=gyro_meas)

    def step_gnss(self, t: float, true_pos_I: np.ndarray,
                  true_vel_I: np.ndarray) -> GNSSMeasurement | None:
        """
        Generate GNSS measurement at time t if measurement is due.

        Args:
            t: Current time [s]
            true_pos_I: True position in inertial frame (UEN) [m] (3,)
            true_vel_I: True velocity in inertial frame (UEN) [m/s] (3,)

        Returns:
            GNSSMeasurement if measurement is due, None otherwise
        """
        if t + 1e-12 < self._next_gnss_t:
            return None

        pos_meas = true_pos_I + self.rng.normal(0, self.gnss_pos_noise_std, 3)
        vel_meas = true_vel_I + self.rng.normal(0, self.gnss_vel_noise_std, 3)

        self._next_gnss_t += self.dt_gnss

        return GNSSMeasurement(t=t, pos=pos_meas, vel=vel_meas)

    def step_radar(self, t: float, true_pos_I: np.ndarray, C_IB: np.ndarray) -> RadarMeasurement | None:
        """
        Generate radar altimeter measurement at time t if measurement is due.

        Radar model: rho = h / c + n_rho, where h = e1^T r_I (altitude),
        c = e1^T C_IB e1 = C_IB[0,0] = cos(tilt) (from formulas_s11.md).

        Args:
            t: Current time [s]
            true_pos_I: True position in inertial frame (UEN) [m] (3,)
            C_IB: DCM from body to inertial (3,3)

        Returns:
            RadarMeasurement if measurement is due, None otherwise
        """
        if t + 1e-12 < self._next_radar_t:
            return None

        h = true_pos_I[0]  # altitude (x-component in UEN)
        c = C_IB[0, 0]     # cos(tilt)

        if abs(c) < 1e-6:
            # Near 90 deg tilt, radar measurement unreliable
            # Return None or use altitude as fallback
            rho_true = h
        else:
            rho_true = h / c

        rho_meas = rho_true + self.rng.normal(0, self.radar_noise_std)

        self._next_radar_t += self.dt_radar

        return RadarMeasurement(t=t, altitude=rho_meas)

    def get_biases(self) -> tuple[np.ndarray, np.ndarray]:
        """Get current bias estimates (for truth comparison)."""
        return self._accel_bias.copy(), self._gyro_bias.copy()

    def set_biases(self, accel_bias: np.ndarray, gyro_bias: np.ndarray) -> None:
        """Set bias states (for testing)."""
        self._accel_bias = accel_bias.copy()
        self._gyro_bias = gyro_bias.copy()


def create_sensor_suite(config: SensorConfig, seed: int | None = None) -> SensorSuite:
    """Factory function to create sensor suite from config."""
    return SensorSuite(config, seed)


if __name__ == "__main__":
    # Quick test
    from ..core.config import SensorConfig

    config = SensorConfig()
    suite = SensorSuite(config, seed=42)

    # Test IMU
    true_accel_B = np.array([0.0, 0.0, 0.0])
    true_omega_B = np.array([0.0, 0.0, 0.0])
    gravity_I = np.array([-9.81, 0.0, 0.0])
    C_IB = np.eye(3)

    print("Testing IMU at 100Hz for 1 second:")
    for i in range(100):
        t = i * 0.01
        meas = suite.step_imu(t, true_accel_B, true_omega_B, gravity_I, C_IB)
        if meas:
            print(f"  t={meas.t:.3f}: accel={meas.accel}, gyro={meas.gyro}")
            break

    # Test GNSS
    suite.reset(seed=42)
    print("\nTesting GNSS at 5Hz for 1 second:")
    for i in range(100):
        t = i * 0.01
        meas = suite.step_gnss(t, np.zeros(3), np.zeros(3))
        if meas:
            print(f"  t={meas.t:.3f}: pos={meas.pos}, vel={meas.vel}")

    # Test Radar
    suite.reset(seed=42)
    print("\nTesting Radar at 20Hz for 1 second:")
    for i in range(100):
        t = i * 0.01
        meas = suite.step_radar(t, 100.0)
        if meas:
            print(f"  t={meas.t:.3f}: altitude={meas.altitude:.3f}")