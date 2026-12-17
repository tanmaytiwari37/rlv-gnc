"""
Multiplicative Extended Kalman Filter (MEKF) for RLV Navigation

State (18):
- Position (3): r_I in UEN frame [m]
- Velocity (3): v_I in UEN frame [m/s]
- Attitude error (3): MRP representation of q_err = q_true ⊗ q_est^-1
- Accelerometer bias (3): b_a [m/s²]
- Gyroscope bias (3): b_g [rad/s]
- Mass (1): Vehicle mass [kg] (optional, can be estimated)
- Mass flow rate (1): mdot [kg/s] (optional)

Measurements:
- IMU: accel (3) + gyro (3) at 100 Hz
- GNSS: position (3) + velocity (3) at 5 Hz
- Radar altimeter: altitude (1) at 20 Hz

MEKF uses multiplicative attitude error: q_true = δq ⊗ q_est
Error state uses MRPs (Modified Rodrigues Parameters) for attitude.
"""

from dataclasses import dataclass

import numpy as np

from ..core.config import VehicleConfig
from ..core.quaternion import (
    quat_exp,
    quat_mul,
    quat_normalize,
    quat_to_dcm,
)


@dataclass
class MEKFConfig:
    """Configuration for MEKF."""
    # Process noise (continuous-time spectral densities)
    accel_noise: float = 0.01           # m/s²/√Hz
    gyro_noise: float = 0.001           # rad/s/√Hz
    accel_bias_rw: float = 1e-4         # m/s²/√s (random walk)
    gyro_bias_rw: float = 1e-5          # rad/s/√s

    # Initial covariance
    pos_init_std: float = 10.0          # m
    vel_init_std: float = 1.0           # m/s
    att_init_std: float = 0.01          # rad
    accel_bias_init_std: float = 0.01   # m/s²
    gyro_bias_init_std: float = 0.001   # rad/s

    # Sensor rates (Hz)
    imu_rate: float = 100.0
    gnss_rate: float = 5.0
    radar_rate: float = 20.0

    # Measurement noise
    gnss_pos_noise: float = 2.0         # m
    gnss_vel_noise: float = 0.1         # m/s
    radar_noise: float = 0.5            # m

    # Gravity
    g: float = 9.80665


class MEKFState:
    """MEKF State container with named access.

    State vector (18): [r_I(3), v_I(3), q_I←B(4), b_a(3), b_g(3), mass(1), mdot(1)]
    Error state (17): [δr(3), δv(3), δθ(3), δb_a(3), δb_g(3), δmass(1), δmdot(1)]
    """

    def __init__(self):
        # Nominal state (18): [r_I(3), v_I(3), q_I←B(4), b_a(3), b_g(3), mass(1), mdot(1)]
        self.x = np.zeros(18)
        self.x[6] = 1.0  # quaternion identity
        self.x[16] = 20000.0  # initial mass
        self.x[17] = 0.0      # initial mdot

        # Covariance (17 x 17): error state uses MRP for attitude (3 instead of 4)
        # [δr(3), δv(3), δθ(3), δb_a(3), δb_g(3), δmass(1), δmdot(1)] = 17
        self.P = np.eye(17) * 1.0

    @property
    def pos(self) -> np.ndarray:
        return self.x[0:3].copy()

    @property
    def vel(self) -> np.ndarray:
        return self.x[3:6].copy()

    @property
    def quat(self) -> np.ndarray:
        return self.x[6:10].copy()

    @property
    def accel_bias(self) -> np.ndarray:
        return self.x[10:13].copy()

    @property
    def gyro_bias(self) -> np.ndarray:
        return self.x[13:16].copy()

    @property
    def mass(self) -> float:
        return self.x[16]

    @property
    def mdot(self) -> float:
        return self.x[17]

    def set_pos(self, pos: np.ndarray):
        self.x[0:3] = pos

    def set_vel(self, vel: np.ndarray):
        self.x[3:6] = vel

    def set_quat(self, quat: np.ndarray):
        self.x[6:10] = quat_normalize(quat)

    def set_biases(self, accel_bias: np.ndarray, gyro_bias: np.ndarray):
        self.x[10:13] = accel_bias
        self.x[13:16] = gyro_bias

    def set_mass(self, mass: float, mdot: float = 0.0):
        self.x[16] = mass
        self.x[17] = mdot


class MEKF:
    """
    Multiplicative Extended Kalman Filter for RLV Navigation.

    Uses error-state formulation with:
    - Multiplicative attitude error (quaternion)
    - MRP representation for covariance (3 params instead of 4)
    - IMU propagation at high rate
    - GNSS and radar updates at lower rates
    """

    def __init__(self, config: MEKFConfig, vehicle: VehicleConfig):
        self.config = config
        self.vehicle = vehicle

        # State
        self.state = MEKFState()

        # Time tracking
        self.last_imu_time = 0.0
        self.last_gnss_time = 0.0
        self.last_radar_time = 0.0

        # Discrete process noise
        self._compute_discrete_noise()

    def _compute_discrete_noise(self):
        """Compute discrete-time process noise covariance for IMU rate."""
        dt = 1.0 / self.config.imu_rate

        # Continuous noise spectral densities
        q_a = float(self.config.accel_noise)**2
        q_g = float(self.config.gyro_noise)**2
        q_ba = float(self.config.accel_bias_rw)**2
        q_bg = float(self.config.gyro_bias_rw)**2

        # Discrete covariance for 17-state error
        self.Q_d = np.zeros((17, 17))

        # Position error from velocity integration
        # Velocity error from accel noise
        self.Q_d[0:3, 0:3] = q_a * dt**3 / 3 * np.eye(3)  # pos-pos
        self.Q_d[0:3, 3:6] = q_a * dt**2 / 2 * np.eye(3)  # pos-vel
        self.Q_d[3:6, 0:3] = q_a * dt**2 / 2 * np.eye(3)  # vel-pos
        self.Q_d[3:6, 3:6] = q_a * dt * np.eye(3)         # vel-vel

        # Attitude error from gyro noise
        self.Q_d[6:9, 6:9] = q_g * dt * np.eye(3)

        # Bias random walks
        self.Q_d[9:12, 9:12] = q_ba * dt * np.eye(3)  # accel bias
        self.Q_d[12:15, 12:15] = q_bg * dt * np.eye(3)  # gyro bias

        # Mass and mdot noise (small)
        self.Q_d[15, 15] = 1e-6 * dt
        self.Q_d[16, 16] = 1e-8 * dt

        # Cross terms
        self.Q_d[3:6, 9:12] = q_a * dt**2 / 2 * np.eye(3)  # vel-accel_bias
        self.Q_d[9:12, 3:6] = q_a * dt**2 / 2 * np.eye(3)

    def initialize(self, pos: np.ndarray, vel: np.ndarray,
                   quat: np.ndarray, accel_bias: np.ndarray = None,
                   gyro_bias: np.ndarray = None, mass: float = None):
        """Initialize filter state."""
        self.state.set_pos(pos)
        self.state.set_vel(vel)
        self.state.set_quat(quat)

        if accel_bias is not None:
            self.state.x[10:13] = accel_bias
        if gyro_bias is not None:
            self.state.x[13:16] = gyro_bias
        if mass is not None:
            self.state.x[16] = mass

        # Initial covariance (17x17): [δr(3), δv(3), δθ(3), δb_a(3), δb_g(3), δmass(1), δmdot(1)]
        self.state.P = np.diag([
            self.config.pos_init_std**2, self.config.pos_init_std**2,
            self.config.pos_init_std**2,
            self.config.vel_init_std**2, self.config.vel_init_std**2,
            self.config.vel_init_std**2,
            self.config.att_init_std**2, self.config.att_init_std**2,
            self.config.att_init_std**2,
            self.config.accel_bias_init_std**2,
            self.config.accel_bias_init_std**2,
            self.config.accel_bias_init_std**2,
            self.config.gyro_bias_init_std**2,
            self.config.gyro_bias_init_std**2,
            self.config.gyro_bias_init_std**2,
            1.0,  # mass variance
            1.0,  # mdot variance
        ])

    def predict_imu(self, accel_meas: np.ndarray, gyro_meas: np.ndarray, dt: float):
        """
        IMU propagation step (time update).

        Args:
            accel_meas: Measured specific force in body frame [m/s²]
            gyro_meas: Measured angular velocity in body frame [rad/s]
            dt: Time step [s]
        """
        # Current state
        r = self.state.pos
        v = self.state.vel
        q = self.state.quat
        b_a = self.state.accel_bias
        b_g = self.state.gyro_bias
        _mass = self.state.mass  # unused but kept for potential future use

        # Correct measurements for bias
        accel_corrected = accel_meas - b_a
        gyro_corrected = gyro_meas - b_g

        # DCM: body to inertial
        C_IB = quat_to_dcm(q)

        # Gravity in inertial frame (UEN: x up)
        g_vec = np.array([-self.config.g, 0.0, 0.0])

        # Specific force in inertial frame
        accel_I = C_IB @ accel_corrected

        # Position and velocity update (trapezoidal integration)
        v_new = v + dt * (accel_I + g_vec)
        r_new = r + dt * 0.5 * (v + v_new)

        # Quaternion update: q_{k+1} = q_k ⊗ exp(0.5 * gyro * dt)
        omega_dt = gyro_corrected * dt
        dq = quat_exp(0.5 * omega_dt)
        q_new = quat_mul(q, dq)
        q_new = quat_normalize(q_new)

        # Update nominal state
        self.state.set_pos(r_new)
        self.state.set_vel(v_new)
        self.state.set_quat(q_new)

        # Covariance propagation: P = F @ P @ F^T + Q
        F = self._compute_state_transition(q, accel_corrected, dt)
        self.state.P = F @ self.state.P @ F.T + self.Q_d * (dt / (1.0 / self.config.imu_rate))

    def _compute_state_transition(self, q: np.ndarray, accel_B: np.ndarray, dt: float) -> np.ndarray:
        """Compute discrete state transition matrix F for error state."""
        C_IB = quat_to_dcm(q)

        # Skew-symmetric of accel in inertial frame
        accel_I = C_IB @ accel_B
        S_accel_I = np.array([
            [0, -accel_I[2], accel_I[1]],
            [accel_I[2], 0, -accel_I[0]],
            [-accel_I[1], accel_I[0], 0]
        ])

        F = np.eye(17)

        # Position-velocity
        F[0:3, 3:6] = dt * np.eye(3)

        # Velocity-attitude
        F[3:6, 6:9] = -dt * S_accel_I

        # Velocity-accel_bias
        F[3:6, 9:12] = -dt * C_IB

        # Attitude-gyro_bias
        F[6:9, 12:15] = -dt * np.eye(3)

        # Mass and mdot are constant (identity on diagonal)
        # Already set by np.eye(17)

        return F

    def update_gnss(self, pos_meas: np.ndarray, vel_meas: np.ndarray):
        """
        GNSS measurement update.

        Measurement model:
            z_pos = r + n_pos
            z_vel = v + n_vel
        """
        # Innovation
        y_pos = pos_meas - self.state.pos
        y_vel = vel_meas - self.state.vel
        y = np.concatenate([y_pos, y_vel])

        # Measurement matrix H (6 x 17)
        H = np.zeros((6, 17))
        H[0:3, 0:3] = np.eye(3)   # Position
        H[3:6, 3:6] = np.eye(3)   # Velocity

        # Measurement noise
        R = np.diag([
            float(self.config.gnss_pos_noise)**2,
            float(self.config.gnss_pos_noise)**2,
            float(self.config.gnss_pos_noise)**2,
            float(self.config.gnss_vel_noise)**2,
            float(self.config.gnss_vel_noise)**2,
            float(self.config.gnss_vel_noise)**2,
        ])

        # Kalman gain and update
        self._measurement_update(y, H, R)

    def update_radar(self, altitude_meas: float):
        """
        Radar altimeter measurement update.

        Measures altitude (position x in UEN frame).
        z_radar = r_x + n_radar
        """
        # Innovation
        y = np.array([altitude_meas - self.state.pos[0]])  # x is altitude in UEN

        # Measurement matrix H (1 x 17)
        H = np.zeros((1, 17))
        H[0, 0] = 1.0  # Position x

        # Measurement noise
        R = np.array([[float(self.config.radar_noise)**2]])

        self._measurement_update(y, H, R)

    def _measurement_update(self, y: np.ndarray, H: np.ndarray, R: np.ndarray):
        """Generic Kalman measurement update."""
        # Ensure y is at least 1D
        y = np.atleast_1d(y)

        # Innovation covariance
        S = H @ self.state.P @ H.T + R

        # Kalman gain
        K = self.state.P @ H.T @ np.linalg.inv(S)

        # State update (error state)
        dx = K @ y

        # Apply error state correction to nominal state
        self._apply_error_state(dx)

        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(17) - K @ H
        self.state.P = I_KH @ self.state.P @ I_KH.T + K @ R @ K.T

        # Ensure symmetry
        self.state.P = 0.5 * (self.state.P + self.state.P.T)

    def _apply_error_state(self, dx: np.ndarray):
        """Apply error state correction to nominal state."""
        # Position error
        self.state.x[0:3] += dx[0:3]

        # Velocity error
        self.state.x[3:6] += dx[3:6]

        # Attitude error (MRP to quaternion)
        mrp_err = dx[6:9]
        sigma_sq = np.dot(mrp_err, mrp_err)
        if sigma_sq < 1.0:
            q_err = np.array([
                (1 - sigma_sq) / (1 + sigma_sq),
                2 * mrp_err[0] / (1 + sigma_sq),
                2 * mrp_err[1] / (1 + sigma_sq),
                2 * mrp_err[2] / (1 + sigma_sq)
            ])
        else:
            # Large angle: use quaternion from MRP directly
            q_err = quat_normalize(np.array([1.0, mrp_err[0], mrp_err[1], mrp_err[2]]))

        # q_true = q_err ⊗ q_est
        q_new = quat_mul(q_err, self.state.quat)
        self.state.set_quat(q_new)

        # Bias errors
        self.state.x[10:13] += dx[9:12]   # accel bias
        self.state.x[13:16] += dx[12:15]  # gyro bias

        # Mass and mdot
        if len(dx) > 15:
            self.state.x[16] += dx[15]  # mass
        if len(dx) > 16:
            self.state.x[17] += dx[16]  # mdot

    def get_state(self) -> np.ndarray:
        """
        Get full 14-state estimate for guidance/control.

        Returns: [r_I(3), v_I(3), q_I←B(4), ω_B(3), mass(1)]
        Note: ω_B is not directly estimated - would need to be from IMU gyro
        """
        # For now, return zero angular velocity (would use gyro measurement in practice)
        state_14 = np.zeros(14)
        state_14[0:3] = self.state.pos
        state_14[3:6] = self.state.vel
        state_14[6:10] = self.state.quat
        state_14[10:13] = np.zeros(3)  # placeholder for omega
        state_14[13] = self.state.mass
        return state_14

    def get_covariance(self) -> np.ndarray:
        """Get 17x17 error state covariance."""
        return self.state.P.copy()


def create_mekf(config: MEKFConfig, vehicle: VehicleConfig) -> MEKF:
    """Factory function to create MEKF."""
    return MEKF(config, vehicle)