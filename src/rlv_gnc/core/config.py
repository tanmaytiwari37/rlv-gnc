"""
Configuration loading from YAML files using dataclasses.
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class VehicleConfig:
    mass_wet: float = 20000.0          # kg
    mass_dry: float = 5000.0           # kg
    Isp: float = 282.0                 # s
    thrust_max: float = 1.0e6          # N
    thrust_min: float = 0.0            # N (0% throttle - allows suicide burn/hover)
    gimbal_max_deg: float = 15.0       # degrees
    gimbal_rate_max_deg_s: float = 20.0  # deg/s
    gimbal_tau: float = 0.05           # s (first-order lag)
    engine_offset: tuple = (-10.0, 0.0, 0.0)  # m in body frame
    inertia_wet: tuple = (1.0e5, 4.0e6, 4.0e6)  # kg m^2 (diag)
    inertia_dry: tuple = (0.5e5, 2.0e6, 2.0e6)
    S_ref: float = 10.0                # m^2 reference area
    C_A: tuple = (0.5, 1.2, 1.2)       # drag coefficients (x, y, z)
    cp_offset: tuple = (2.0, 0.0, 0.0)     # center of pressure offset in body frame


@dataclass
class EnvironmentConfig:
    rho0: float = 1.225                # kg/m^3 sea level density
    H_scale: float = 8500.0            # m scale height
    g: float = 9.80665                 # m/s^2
    wind_mean: tuple = (0.0, 0.0, 0.0)    # m/s constant wind


@dataclass
class SensorConfig:
    # IMU
    imu_rate: float = 100.0            # Hz
    accel_noise: float = 0.01          # m/s^2/sqrt(Hz)
    gyro_noise: float = 0.001          # rad/s/sqrt(Hz)
    accel_bias_rw: float = 1e-4        # m/s^2/sqrt(s) random walk
    gyro_bias_rw: float = 1e-5         # rad/s/sqrt(s)
    # GNSS
    gnss_rate: float = 5.0             # Hz
    gnss_pos_noise: float = 2.0        # m
    gnss_vel_noise: float = 0.1        # m/s
    # Radar altimeter
    radar_rate: float = 20.0           # Hz
    radar_noise: float = 0.5           # m


@dataclass
class GuidanceConfig:
    replan_rate: float = 0.5           # Hz
    N_nodes: int = 30                  # discretization nodes for replans
    N_nodes_initial: int = 40          # for initial solve
    max_iters_cold: int = 15
    max_iters_warm: int = 3
    trust_region_initial: float = 1.0
    trust_region_min: float = 0.01
    virtual_control_weight: float = 1e3
    glide_slope_angle_deg: float = 70.0  # from vertical
    max_tilt_deg: float = 30.0
    max_omega_deg_s: float = 20.0


@dataclass
class ControlConfig:
    control_rate: float = 50.0         # Hz
    # TV-LQR
    Q_pos: float = 10.0
    Q_vel: float = 1.0
    Q_att: float = 100.0
    Q_omega: float = 10.0
    R_thrust: float = 0.01
    R_gimbal: float = 1.0
    # Attitude PD
    Kp_att: float = 5.0
    Kd_att: float = 2.0


@dataclass
class SimConfig:
    dt_plant: float = 0.002            # s (500 Hz)
    dt_nav: float = 0.01               # s (100 Hz)
    dt_control: float = 0.02           # s (50 Hz)
    dt_guidance: float = 2.0           # s (0.5 Hz)
    t_final: float = 60.0              # s max sim time
    log_rate: float = 50.0             # Hz decimated logging for MC
    init_altitude: float = 1000.0      # m
    init_downrange: float = 300.0      # m
    init_velocity: tuple = (-50.0, 0.0, -10.0)  # m/s (UEN)
    init_attitude_deg: tuple = (0.0, 0.0, 0.0)  # deg
    init_omega: tuple = (0.0, 0.0, 0.0)         # rad/s


@dataclass
class Config:
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    sim: SimConfig = field(default_factory=SimConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(
            vehicle=VehicleConfig(**data.get("vehicle", {})),
            environment=EnvironmentConfig(**data.get("environment", {})),
            sensors=SensorConfig(**data.get("sensors", {})),
            guidance=GuidanceConfig(**data.get("guidance", {})),
            control=ControlConfig(**data.get("control", {})),
            sim=SimConfig(**data.get("sim", {})),
        )

    def to_yaml(self, path: str | Path) -> None:
        data = {
            "vehicle": self.vehicle.__dict__,
            "environment": self.environment.__dict__,
            "sensors": self.sensors.__dict__,
            "guidance": self.guidance.__dict__,
            "control": self.control.__dict__,
            "sim": self.sim.__dict__,
        }
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)


def load_config(path: str | Path | None = None) -> Config:
    """Load config from YAML, or return defaults if path is None."""
    if path is None:
        return Config()
    return Config.from_yaml(path)