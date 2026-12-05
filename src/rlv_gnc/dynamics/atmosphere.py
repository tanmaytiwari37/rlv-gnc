"""
Atmosphere Models for RLV Simulation

Provides exponential atmosphere model with optional wind profiles.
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

from ..core.config import EnvironmentConfig


@nb.njit(cache=True, fastmath=False)
def density(altitude: float, rho0: float, H_scale: float) -> float:
    """
    Exponential atmosphere density model.

    Args:
        altitude: Height above reference [m] (positive up)
        rho0: Sea-level density [kg/m³]
        H_scale: Scale height [m]

    Returns:
        Density at altitude [kg/m³]
    """
    if altitude < 0:
        altitude = 0.0
    return rho0 * np.exp(-altitude / H_scale)


@nb.njit(cache=True, fastmath=False)
def pressure(altitude: float, p0: float, H_scale: float) -> float:
    """Exponential atmosphere pressure model."""
    if altitude < 0:
        altitude = 0.0
    return p0 * np.exp(-altitude / H_scale)


@nb.njit(cache=True, fastmath=False)
def temperature(altitude: float, T0: float, lapse_rate: float) -> float:
    """Linear temperature model with lapse rate."""
    return T0 - lapse_rate * altitude


@nb.njit(cache=True, fastmath=False)
def winds(altitude: float, wind_mean: np.ndarray,
          wind_shear: np.ndarray = None) -> np.ndarray:
    """
    Wind velocity at altitude.

    Args:
        altitude: Height [m]
        wind_mean: Constant wind vector [m/s] in inertial frame
        wind_shear: Optional wind shear coefficients [m/s per m]

    Returns:
        Wind velocity in inertial frame [m/s]
    """
    wind = wind_mean.copy()
    if wind_shear is not None:
        wind += wind_shear * altitude
    return wind


class AtmosphereModel:
    """
    Atmosphere model with exponential density and configurable winds.

    Supports:
    - Exponential density/pressure
    - Constant or altitude-varying winds
    - Optional turbulence (future)
    """

    def __init__(self, config: EnvironmentConfig):
        self.rho0 = config.rho0
        self.H_scale = config.H_scale
        self.g = config.g
        self.wind_mean = np.array(config.wind_mean, dtype=np.float64)
        # Standard sea-level values
        self.p0 = 101325.0  # Pa
        self.T0 = 288.15    # K
        self.lapse_rate = 0.0065  # K/m

    def get_density(self, altitude: float) -> float:
        """Get density at altitude."""
        return density(altitude, self.rho0, self.H_scale)

    def get_pressure(self, altitude: float) -> float:
        """Get pressure at altitude."""
        return pressure(altitude, self.p0, self.H_scale)

    def get_temperature(self, altitude: float) -> float:
        """Get temperature at altitude."""
        return temperature(altitude, self.T0, self.lapse_rate)

    def get_wind(self, altitude: float) -> np.ndarray:
        """Get wind velocity at altitude."""
        return winds(altitude, self.wind_mean)

    def get_speed_of_sound(self, altitude: float) -> float:
        """Get speed of sound at altitude."""
        T = self.get_temperature(altitude)
        gamma = 1.4
        R = 287.058  # J/(kg·K)
        return np.sqrt(gamma * R * T)

    def get_dynamic_viscosity(self, altitude: float) -> float:
        """Sutherland's law for dynamic viscosity."""
        T = self.get_temperature(altitude)
        T0 = 288.15
        mu0 = 1.7894e-5
        S = 110.4
        return mu0 * (T / T0)**1.5 * (T0 + S) / (T + S)

    def get_kinematic_viscosity(self, altitude: float) -> float:
        """Kinematic viscosity = dynamic viscosity / density."""
        return self.get_dynamic_viscosity(altitude) / self.get_density(altitude)


def create_atmosphere(config: EnvironmentConfig) -> AtmosphereModel:
    """Factory function to create atmosphere model from config."""
    return AtmosphereModel(config)