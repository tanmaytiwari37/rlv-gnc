"""
15-State Multiplicative EKF (MEKF) for RLV Navigation.

State: [dr, dv, dtheta, db_a, db_g] (15 states)
- dr: position error in inertial frame (UEN) [m]
- dv: velocity error in inertial frame [m/s]
- dtheta: attitude error (small angle, body frame) [rad]
- db_a: accelerometer bias error [m/s^2]
- db_g: gyro bias error [rad/s]

Reference frames: UEN inertial (x=up), FRD body
Quaternion: Hamilton scalar-first q_I←B (body to inertial)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.config import SensorConfig
from ..core.quaternion import quat_mul, quat_normalize, quat_to_dcm


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix [v x] for 3-vector."""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0]
    ])


@dataclass
class MEKFState:
    """MEKF nominal state."""
    r_I: np.ndarray      # Position in inertial frame (UEN) [m] (3,)
    v_I: np.ndarray      # Velocity in inertial frame [m/s] (3,)
    q_IB: np.ndarray     # Quaternion body->inertial (4,)
    b_a: np.ndarray      # Accelerometer bias [m/s^2] (3,)
    b_g: np.ndarray      # Gyro bias [rad/s] (3,)
    P: np.ndarray        # Error covariance (15, 15)

    def copy(self) -> MEKFState:
        return MEKFState(
            r_I=self.r_I.copy(),
            v_I=self.v_I.copy(),
            q_IB=self.q_IB.copy(),
            b_a=self.b_a.copy(),
            b_g=self.b_g.copy(),
            P=self.P.copy()
        )


@dataclass
class MEKFConfig:
    """MEKF configuration from SensorConfig."""
    # IMU noise densities (continuous)
    sigma_a: float       # Accelerometer noise density [m/s^2/sqrt(Hz)]
    sigma_g: float       # Gyro noise density [rad/s/sqrt(Hz)]
    sigma_ba: float      # Accel bias random walk [m/s^2/sqrt(s)]
    sigma_bg: float      # Gyro bias random walk [rad/s/sqrt(s)]

    # GNSS noise
    gnss_pos_std: float  # GNSS position noise [m]
    gnss_vel_std: float  # GNSS velocity noise [m/s]

    # Radar noise
    radar_std: float     # Radar altitude noise [m]

    # Gravity
    g: float = 9.81

    @classmethod
    def from_sensor_config(cls, config: SensorConfig, g: float = 9.81) -> MEKFConfig:
        return cls(
            sigma_a=config.accel_noise,
            sigma_g=config.gyro_noise,
            sigma_ba=config.accel_bias_rw,
            sigma_bg=config.gyro_bias_rw,
            gnss_pos_std=config.gnss_pos_noise,
            gnss_vel_std=config.gnss_vel_noise,
            radar_std=config.radar_noise,
            g=g
        )


class MEKF15:
    """
    15-State Multiplicative EKF for navigation.

    Propagates nominal state using bias-corrected IMU measurements.
    Updates with GNSS position/velocity and radar altitude.
    """

    def __init__(self, config: MEKFConfig):
        self.cfg = config
        self.g_I = np.array([-config.g, 0.0, 0.0])  # UEN: x=up

        # Continuous-time process noise covariance Qc (12x12 for [n_a, n_g, n_ba, n_bg])
        # Qc = diag(sigma_a^2 I, sigma_g^2 I, sigma_ba^2 I, sigma_bg^2 I)
        self.Qc = np.zeros((12, 12))
        self.Qc[0:3, 0:3] = config.sigma_a**2 * np.eye(3)
        self.Qc[3:6, 3:6] = config.sigma_g**2 * np.eye(3)
        self.Qc[6:9, 6:9] = config.sigma_ba**2 * np.eye(3)
        self.Qc[9:12, 9:12] = config.sigma_bg**2 * np.eye(3)

        # Measurement noise covariances
        self.R_gnss_pos = config.gnss_pos_std**2 * np.eye(3)
        self.R_gnss_vel = config.gnss_vel_std**2 * np.eye(3)
        self.R_radar = config.radar_std**2

        # State transition indices
        self.IDX_DR = slice(0, 3)
        self.IDX_DV = slice(3, 6)
        self.IDX_DTHETA = slice(6, 9)
        self.IDX_DBA = slice(9, 12)
        self.IDX_DBG = slice(12, 15)

    def initialize(self, r_I: np.ndarray, v_I: np.ndarray, q_IB: np.ndarray,
                   P0: np.ndarray | None = None,
                   b_a: np.ndarray | None = None,
                   b_g: np.ndarray | None = None) -> MEKFState:
        """Initialize MEKF state."""
        if b_a is None:
            b_a = np.zeros(3)
        if b_g is None:
            b_g = np.zeros(3)
        if P0 is None:
            # Default initial covariance
            P0 = np.diag([
                10.0, 10.0, 10.0,      # position [m^2]
                1.0, 1.0, 1.0,         # velocity [m^2/s^2]
                np.deg2rad(1.0)**2, np.deg2rad(1.0)**2, np.deg2rad(1.0)**2,  # attitude [rad^2]
                1e-4, 1e-4, 1e-4,      # accel bias [m^2/s^4]
                1e-6, 1e-6, 1e-6       # gyro bias [rad^2/s^2]
            ])

        return MEKFState(
            r_I=r_I.copy(),
            v_I=v_I.copy(),
            q_IB=quat_normalize(q_IB),
            b_a=b_a.copy(),
            b_g=b_g.copy(),
            P=P0.copy()
        )

    def _build_F(self, C_hat: np.ndarray, a_hat: np.ndarray, w_hat: np.ndarray) -> np.ndarray:
        """Build continuous-time state transition matrix F (15x15)."""
        F = np.zeros((15, 15))

        # dr_dot = dv
        F[self.IDX_DR, self.IDX_DV] = np.eye(3)

        # dv_dot = -C_hat [a_hat x] dtheta - C_hat db_a - C_hat n_a
        F[self.IDX_DV, self.IDX_DTHETA] = -C_hat @ skew_symmetric(a_hat)
        F[self.IDX_DV, self.IDX_DBA] = -C_hat

        # dtheta_dot = -[w_hat x] dtheta - db_g - n_g
        F[self.IDX_DTHETA, self.IDX_DTHETA] = -skew_symmetric(w_hat)
        F[self.IDX_DTHETA, self.IDX_DBG] = -np.eye(3)

        # db_a_dot = 0, db_g_dot = 0 (biases modeled as random walk, F=0 for biases)

        return F

    def _build_G(self, C_hat: np.ndarray) -> np.ndarray:
        """Build continuous-time noise input matrix G (15x12)."""
        G = np.zeros((15, 12))

        # dv_dot noise: -C_hat n_a
        G[self.IDX_DV, 0:3] = -C_hat

        # dtheta_dot noise: -n_g
        G[self.IDX_DTHETA, 3:6] = -np.eye(3)

        # db_a_dot noise: n_ba
        G[self.IDX_DBA, 6:9] = np.eye(3)

        # db_g_dot noise: n_bg
        G[self.IDX_DBG, 9:12] = np.eye(3)

        return G

    def predict(self, state: MEKFState, a_meas: np.ndarray, w_meas: np.ndarray,
                dt: float) -> MEKFState:
        """
        Predict step using IMU measurements.

        Args:
            state: Current MEKF state
            a_meas: Accelerometer measurement in body frame [m/s^2] (3,)
            w_meas: Gyro measurement in body frame [rad/s] (3,)
            dt: Time step [s]

        Returns:
            Updated MEKF state
        """
        # Bias-corrected measurements
        a_hat = a_meas - state.b_a
        w_hat = w_meas - state.b_g

        # Nominal propagation using 2nd order trapezoidal rule for position/velocity
        # (matches the 2nd order Phi = I + F*dt + 0.5*(F*dt)^2 used for covariance)
        C_hat = quat_to_dcm(state.q_IB)

        # Acceleration at start of step
        a_start = C_hat @ a_hat + self.g_I

        # Quaternion propagation (exact exponential map for constant angular velocity)
        # q(Δt) = exp(0.5 * w_hat * dt) = [cos(|w_hat|*dt/2), sin(|w_hat|*dt/2) * w_hat/|w_hat|]
        rot_vec = w_hat * dt
        theta = np.linalg.norm(rot_vec)
        if theta < 1e-12:
            dq = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            half_theta = 0.5 * theta
            dq = np.array([np.cos(half_theta), *(np.sin(half_theta) / theta * rot_vec)])
        q_new = quat_normalize(quat_mul(state.q_IB, dq))
        C_new = quat_to_dcm(q_new)

        # Acceleration at end of step
        a_end = C_new @ a_hat + self.g_I

        # Trapezoidal rule for velocity
        v_new = state.v_I + 0.5 * dt * (a_start + a_end)

        # Trapezoidal rule for position
        r_new = state.r_I + 0.5 * dt * (state.v_I + v_new)

        # Update nominal state
        state.r_I = r_new
        state.v_I = v_new
        state.q_IB = q_new

        # Build F and G matrices at start of step (for covariance)
        F = self._build_F(C_hat, a_hat, w_hat)
        G = self._build_G(C_hat)

        # Discrete-time state transition: Phi = I + F*dt + 0.5*(F*dt)^2
        Fdt = F * dt
        Phi = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)

        # Discrete-time process noise: Qd = G Qc G^T dt
        Qd = (G @ self.Qc @ G.T) * dt

        # Covariance propagation
        state.P = Phi @ state.P @ Phi.T + Qd

        # Ensure symmetry
        state.P = 0.5 * (state.P + state.P.T)

        return state

    def update_gnss_pos(self, state: MEKFState, z_pos: np.ndarray) -> MEKFState:
        """Update with GNSS position measurement."""
        # Measurement model: h(x) = r_I, H = [I 0 0 0 0]
        H = np.zeros((3, 15))
        H[:, self.IDX_DR] = np.eye(3)

        y = z_pos - state.r_I
        S = H @ state.P @ H.T + self.R_gnss_pos
        K = state.P @ H.T @ np.linalg.inv(S)

        dx = K @ y
        state = self._inject(state, dx)

        # Joseph form covariance update
        I_KH = np.eye(15) - K @ H
        state.P = I_KH @ state.P @ I_KH.T + K @ self.R_gnss_pos @ K.T
        state.P = 0.5 * (state.P + state.P.T)

        return state

    def update_gnss_vel(self, state: MEKFState, z_vel: np.ndarray) -> MEKFState:
        """Update with GNSS velocity measurement."""
        # Measurement model: h(x) = v_I, H = [0 I 0 0 0]
        H = np.zeros((3, 15))
        H[:, self.IDX_DV] = np.eye(3)

        y = z_vel - state.v_I
        S = H @ state.P @ H.T + self.R_gnss_vel
        K = state.P @ H.T @ np.linalg.inv(S)

        dx = K @ y
        state = self._inject(state, dx)

        I_KH = np.eye(15) - K @ H
        state.P = I_KH @ state.P @ I_KH.T + K @ self.R_gnss_vel @ K.T
        state.P = 0.5 * (state.P + state.P.T)

        return state

    def radar_jacobian(self, state: MEKFState) -> np.ndarray:
        """Analytic measurement Jacobian H_rho (1x15) for the radar altimeter.

        Radar model (docs/formulas_s11.md): rho = h / c, with h = e1^T r_I
        (altitude, x-component in UEN) and c = e1^T C_IB e1 = C_IB[0, 0] =
        cos(tilt). Linearized about the nominal state with the error convention
        e = x_true - x_est (q_true = q_est (x) dq(dtheta)):

            H_rho = [(1/c) e1^T,  0_{1x3},  (h/c^2) e1^T C_IB [e1 x],  0_{1x3},  0_{1x3}]

        Columns are ordered [dr, dv, dtheta, db_a, db_g]. Returns a zero row
        when |c| < 1e-6 (near-90 deg tilt: radar geometry degenerate). This is
        the same linearization used by update_radar().
        """
        C_hat = quat_to_dcm(state.q_IB)
        h_hat = state.r_I[0]
        c_hat = C_hat[0, 0]

        H = np.zeros((1, 15))
        if abs(c_hat) < 1e-6:
            return H

        e1 = np.array([1.0, 0.0, 0.0])
        e1_cross = skew_symmetric(e1)

        # Position part: (1/c) e1^T
        H[0, self.IDX_DR] = (1.0 / c_hat) * e1
        # Attitude part: (h/c^2) e1^T C [e1 x]
        H[0, self.IDX_DTHETA] = (h_hat / (c_hat * c_hat)) * (e1 @ C_hat @ e1_cross)
        return H

    def update_radar(self, state: MEKFState, rho_meas: float) -> MEKFState:
        """Update with radar altimeter measurement."""
        # Radar model: rho = h / c + n_rho
        # h = e1^T r_I (altitude = x-component in UEN)
        # c = e1^T C e1 = cos(tilt) = C[0,0]
        # Linearized: H_rho = [(1/c) e1^T, 0, (h/c^2) e1^T C [e1 x], 0, 0]

        C_hat = quat_to_dcm(state.q_IB)
        h_hat = state.r_I[0]  # altitude (x-component in UEN)
        c_hat = C_hat[0, 0]   # cos(tilt)

        if abs(c_hat) < 1e-6:
            # Near 90 deg tilt, radar measurement unreliable
            return state

        # Analytic radar Jacobian (production linearization)
        H = self.radar_jacobian(state)

        # Predicted measurement
        rho_pred = h_hat / c_hat
        y = np.array([rho_meas - rho_pred])

        S = H @ state.P @ H.T + self.R_radar
        K = state.P @ H.T @ np.linalg.inv(S)
        # Ensure K is 2D (15, 1) for proper matrix multiplication
        if K.ndim == 1:
            K = K.reshape(-1, 1)

        dx = (K @ y).flatten()
        state = self._inject(state, dx)

        I_KH = np.eye(15) - K @ H
        # R_radar is scalar, treat as 1x1 for Joseph form
        state.P = I_KH @ state.P @ I_KH.T + K @ np.array([[self.R_radar]]) @ K.T
        state.P = 0.5 * (state.P + state.P.T)

        return state

    def _inject(self, state: MEKFState, dx: np.ndarray) -> MEKFState:
        """Inject error state correction into nominal state."""
        dr = dx[self.IDX_DR]
        dv = dx[self.IDX_DV]
        dtheta = dx[self.IDX_DTHETA]
        db_a = dx[self.IDX_DBA]
        db_g = dx[self.IDX_DBG]

        # Position and velocity
        state.r_I += dr
        state.v_I += dv

        # Quaternion: q_hat = q_hat ⊗ [1, 0.5 * dtheta]
        if np.linalg.norm(dtheta) > 1e-12:
            dq = np.array([1.0, *(0.5 * dtheta)])
            dq = quat_normalize(dq)
            state.q_IB = quat_normalize(quat_mul(state.q_IB, dq))

        # Biases
        state.b_a += db_a
        state.b_g += db_g

        # Covariance reset (first-order approximation G_r ≈ I)
        # G_r = blkdiag(I, I, I - [0.5 dtheta x], I, I)
        if np.linalg.norm(dtheta) > 1e-12:
            G_r = np.eye(15)
            G_r[self.IDX_DTHETA, self.IDX_DTHETA] = np.eye(3) - 0.5 * skew_symmetric(dtheta)
            state.P = G_r @ state.P @ G_r.T
            state.P = 0.5 * (state.P + state.P.T)

        return state

    def step(self, state: MEKFState, a_meas: np.ndarray, w_meas: np.ndarray,
             dt: float,
             gnss_pos: np.ndarray | None = None,
             gnss_vel: np.ndarray | None = None,
             radar_alt: float | None = None) -> MEKFState:
        """
        Full MEKF step: predict + optional updates.

        Args:
            state: Current state
            a_meas: Accelerometer measurement [m/s^2]
            w_meas: Gyro measurement [rad/s]
            dt: IMU time step [s]
            gnss_pos: GNSS position measurement [m] (or None)
            gnss_vel: GNSS velocity measurement [m/s] (or None)
            radar_alt: Radar altitude measurement [m] (or None)

        Returns:
            Updated state
        """
        # Predict
        state = self.predict(state, a_meas, w_meas, dt)

        # Update with measurements (if available)
        if gnss_pos is not None:
            state = self.update_gnss_pos(state, gnss_pos)

        if gnss_vel is not None:
            state = self.update_gnss_vel(state, gnss_vel)

        if radar_alt is not None:
            state = self.update_radar(state, radar_alt)

        return state


def create_mekf15(config: SensorConfig, g: float = 9.81) -> MEKF15:
    """Factory function to create MEKF15 from sensor config."""
    mekf_config = MEKFConfig.from_sensor_config(config, g)
    return MEKF15(mekf_config)


if __name__ == "__main__":
    # Quick test
    from ..core.config import SensorConfig

    config = SensorConfig()
    mekf = create_mekf15(config)

    # Initialize
    r0 = np.array([1000.0, 0.0, 0.0])
    v0 = np.array([-50.0, 0.0, -10.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])

    state = mekf.initialize(r0, v0, q0)
    print(f"Initial state: r={state.r_I}, v={state.v_I}, q={state.q_IB}")
    print(f"Initial P diag: {np.diag(state.P)}")

    # Simulate a few IMU steps
    a_meas = np.array([0.0, 0.0, 9.81])  # Specific force (hover)
    w_meas = np.zeros(3)
    dt = 0.01

    for _i in range(10):
        state = mekf.predict(state, a_meas, w_meas, dt)

    print("\nAfter 10 predict steps:")
    print(f"  r={state.r_I}")
    print(f"  v={state.v_I}")
    print(f"  q={state.q_IB}")
    print(f"  P diag: {np.diag(state.P)}")