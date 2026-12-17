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

    def __post_init__(self):
        # Cast numeric fields from YAML (which may load as strings)
        self.mass_wet = float(self.mass_wet)
        self.mass_dry = float(self.mass_dry)
        self.Isp = float(self.Isp)
        self.thrust_max = float(self.thrust_max)
        self.thrust_min = float(self.thrust_min)
        self.gimbal_max_deg = float(self.gimbal_max_deg)
        self.gimbal_rate_max_deg_s = float(self.gimbal_rate_max_deg_s)
        self.gimbal_tau = float(self.gimbal_tau)
        self.S_ref = float(self.S_ref)

        # Cast tuples to numpy arrays for consistent indexing
        self.engine_offset = tuple(float(x) for x in self.engine_offset)
        self.inertia_wet = tuple(float(x) for x in self.inertia_wet)
        self.inertia_dry = tuple(float(x) for x in self.inertia_dry)
        self.C_A = tuple(float(x) for x in self.C_A)
        self.cp_offset = tuple(float(x) for x in self.cp_offset)

        # Asserts for physical validity
        assert self.mass_wet > self.mass_dry > 0, "mass_wet must be > mass_dry > 0"
        assert self.thrust_max > self.thrust_min >= 0, "thrust_max > thrust_min >= 0"
        assert self.gimbal_max_deg > 0, "gimbal_max_deg must be positive"
        assert self.gimbal_rate_max_deg_s > 0, "gimbal_rate_max_deg_s must be positive"
        assert self.Isp > 0, "Isp must be positive"


@dataclass
class EnvironmentConfig:
    rho0: float = 1.225                # kg/m^3 sea level density
    H_scale: float = 8500.0            # m scale height
    g: float = 9.80665                 # m/s^2
    wind_mean: tuple = (0.0, 0.0, 0.0)    # m/s constant wind

    def __post_init__(self):
        self.rho0 = float(self.rho0)
        self.H_scale = float(self.H_scale)
        self.g = float(self.g)
        self.wind_mean = tuple(float(x) for x in self.wind_mean)
        assert self.rho0 > 0, "rho0 must be positive"
        assert self.H_scale > 0, "H_scale must be positive"
        assert self.g > 0, "g must be positive"


@dataclass
class SensorConfig:
    # IMU
    imu_rate: float = 100.0            # Hz
    accel_noise: float = 0.01          # m/s^2/sqrt(Hz)
    gyro_noise: float = 0.001          # rad/s/sqrt(Hz)
    accel_bias_rw: float = 1.0e-4      # m/s^2/sqrt(s) random walk
    gyro_bias_rw: float = 1.0e-5       # rad/s/sqrt(s)
    # GNSS
    gnss_rate: float = 5.0             # Hz
    gnss_pos_noise: float = 2.0        # m
    gnss_vel_noise: float = 0.1        # m/s
    # Radar altimeter
    radar_rate: float = 20.0           # Hz
    radar_noise: float = 0.5           # m

    def __post_init__(self):
        self.imu_rate = float(self.imu_rate)
        self.accel_noise = float(self.accel_noise)
        self.gyro_noise = float(self.gyro_noise)
        self.accel_bias_rw = float(self.accel_bias_rw)
        self.gyro_bias_rw = float(self.gyro_bias_rw)
        self.gnss_rate = float(self.gnss_rate)
        self.gnss_pos_noise = float(self.gnss_pos_noise)
        self.gnss_vel_noise = float(self.gnss_vel_noise)
        self.radar_rate = float(self.radar_rate)
        self.radar_noise = float(self.radar_noise)
        # Assert every sensor field is a float (catches YAML string parsing issues)
        assert isinstance(self.imu_rate, float), "imu_rate must be float"
        assert isinstance(self.accel_noise, float), "accel_noise must be float"
        assert isinstance(self.gyro_noise, float), "gyro_noise must be float"
        assert isinstance(self.accel_bias_rw, float), "accel_bias_rw must be float"
        assert isinstance(self.gyro_bias_rw, float), "gyro_bias_rw must be float"
        assert isinstance(self.gnss_rate, float), "gnss_rate must be float"
        assert isinstance(self.gnss_pos_noise, float), "gnss_pos_noise must be float"
        assert isinstance(self.gnss_vel_noise, float), "gnss_vel_noise must be float"
        assert isinstance(self.radar_rate, float), "radar_rate must be float"
        assert isinstance(self.radar_noise, float), "radar_noise must be float"
        assert self.imu_rate > 0, "imu_rate must be positive"
        assert self.gnss_rate > 0, "gnss_rate must be positive"
        assert self.radar_rate > 0, "radar_rate must be positive"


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

    def __post_init__(self):
        self.replan_rate = float(self.replan_rate)
        self.N_nodes = int(self.N_nodes)
        self.N_nodes_initial = int(self.N_nodes_initial)
        self.max_iters_cold = int(self.max_iters_cold)
        self.max_iters_warm = int(self.max_iters_warm)
        self.trust_region_initial = float(self.trust_region_initial)
        self.trust_region_min = float(self.trust_region_min)
        self.virtual_control_weight = float(self.virtual_control_weight)
        self.glide_slope_angle_deg = float(self.glide_slope_angle_deg)
        self.max_tilt_deg = float(self.max_tilt_deg)
        self.max_omega_deg_s = float(self.max_omega_deg_s)
        assert self.N_nodes > 0, "N_nodes must be positive"
        assert self.max_iters_cold > 0, "max_iters_cold must be positive"
        assert (
            0 < self.trust_region_min <= self.trust_region_initial
        ), "trust_region_min must be > 0 and <= trust_region_initial"
        assert (
            self.glide_slope_angle_deg > 0 and self.glide_slope_angle_deg < 90
        ), "glide_slope_angle_deg must be in (0, 90)"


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

    def __post_init__(self):
        self.control_rate = float(self.control_rate)
        self.Q_pos = float(self.Q_pos)
        self.Q_vel = float(self.Q_vel)
        self.Q_att = float(self.Q_att)
        self.Q_omega = float(self.Q_omega)
        self.R_thrust = float(self.R_thrust)
        self.R_gimbal = float(self.R_gimbal)
        self.Kp_att = float(self.Kp_att)
        self.Kd_att = float(self.Kd_att)
        assert self.control_rate > 0, "control_rate must be positive"
        assert self.Q_pos >= 0 and self.Q_vel >= 0, "Q weights must be non-negative"
        assert self.R_thrust > 0 and self.R_gimbal > 0, "R weights must be positive"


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

    def __post_init__(self):
        self.dt_plant = float(self.dt_plant)
        self.dt_nav = float(self.dt_nav)
        self.dt_control = float(self.dt_control)
        self.dt_guidance = float(self.dt_guidance)
        self.t_final = float(self.t_final)
        self.log_rate = float(self.log_rate)
        self.init_altitude = float(self.init_altitude)
        self.init_downrange = float(self.init_downrange)
        self.init_velocity = tuple(float(x) for x in self.init_velocity)
        self.init_attitude_deg = tuple(float(x) for x in self.init_attitude_deg)
        self.init_omega = tuple(float(x) for x in self.init_omega)
        assert (
            self.dt_plant > 0
            and self.dt_nav > 0
            and self.dt_control > 0
            and self.dt_guidance > 0
        ), "all dt must be positive"
        assert (
            abs(self.dt_nav / self.dt_plant - round(self.dt_nav / self.dt_plant)) < 1e-9
        ), "dt_nav must be integer multiple of dt_plant"
        assert (
            abs(self.dt_control / self.dt_plant - round(self.dt_control / self.dt_plant)) < 1e-9
        ), "dt_control must be integer multiple of dt_plant"
        assert (
            abs(self.dt_guidance / self.dt_plant - round(self.dt_guidance / self.dt_plant)) < 1e-9
        ), "dt_guidance must be integer multiple of dt_plant"
        assert self.t_final > 0, "t_final must be positive"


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