"""
Multi-Rate Scheduler for RLV GNC Closed-Loop Simulation

Executes different components at their specified rates:
- Plant (dynamics): 500 Hz (dt = 0.002 s)
- Navigation (MEKF): 100 Hz (dt = 0.01 s)
- Control (TV-LQR): 50 Hz (dt = 0.02 s)
- Guidance (replanner): 0.5 Hz (dt = 2.0 s)
- Logging: 50 Hz (decimated)

Uses a fixed-step scheduler with sub-cycling.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Callable
from collections import defaultdict

from ..core.config import VehicleConfig, EnvironmentConfig, SimConfig, GuidanceConfig, ControlConfig, SensorConfig
from ..dynamics.rigid_body_6dof import (
    State6DOF,
    rigid_body_ode,
    make_initial_state,
    IDX_POS,
    IDX_VEL,
    IDX_QUAT,
    IDX_OMEGA,
)
from ..core.quaternion import quat_to_dcm
from ..dynamics.atmosphere import AtmosphereModel, create_atmosphere
from ..dynamics.actuators import ActuatorModel, create_actuators
from ..guidance.trajectory import Trajectory
from ..guidance.replanner import GuidanceReplanner, ReplanConfig
from ..control.tv_lqr import TVLQR, TVLQRConfig
from ..navigation.mekf import MEKF, MEKFConfig


@dataclass
class SchedulerConfig:
    """Configuration for multi-rate scheduler."""
    dt_plant: float = 0.002       # 500 Hz
    dt_nav: float = 0.01          # 100 Hz
    dt_control: float = 0.02      # 50 Hz
    dt_guidance: float = 2.0      # 0.5 Hz
    t_final: float = 60.0
    log_rate: float = 50.0        # Hz for logging (decimated)

    # Initial conditions
    init_altitude: float = 1000.0
    init_downrange: float = 1000.0
    init_velocity: tuple = (-50.0, 0.0, -10.0)
    init_attitude_deg: tuple = (0.0, 0.0, 0.0)
    init_omega: tuple = (0.0, 0.0, 0.0)


class SimulationLog:
    """Container for simulation logs."""

    def __init__(self, max_steps: int):
        self.max_steps = max_steps
        self.step = 0

        # Time
        self.time = np.zeros(max_steps)

        # True state (14: pos, vel, quat, omega, mass)
        self.true_state = np.zeros((max_steps, 14))

        # Navigation state (14: pos, vel, quat, omega, mass)
        self.nav_state = np.zeros((max_steps, 14))

        # Control commands
        self.thrust_cmd = np.zeros(max_steps)
        self.gimbal_cmd = np.zeros((max_steps, 3))

        # Actuator actuals
        self.thrust_actual = np.zeros(max_steps)
        self.gimbal_actual = np.zeros((max_steps, 3))

        # Guidance reference
        self.ref_position = np.zeros((max_steps, 3))
        self.ref_velocity = np.zeros((max_steps, 3))
        self.ref_quaternion = np.zeros((max_steps, 4))
        self.ref_thrust = np.zeros(max_steps)

        # Replan events
        self.replan_times = []
        self.replan_success = []

    def log_step(self, t: float, true_state: np.ndarray, nav_state: np.ndarray,
                 thrust_cmd: float, gimbal_cmd: np.ndarray,
                 thrust_actual: float, gimbal_actual: np.ndarray,
                 ref_point=None):
        """Log a simulation step."""
        if self.step >= self.max_steps:
            return

        self.time[self.step] = t
        self.true_state[self.step] = true_state
        self.nav_state[self.step] = nav_state
        self.thrust_cmd[self.step] = thrust_cmd
        self.gimbal_cmd[self.step] = gimbal_cmd
        self.thrust_actual[self.step] = thrust_actual
        self.gimbal_actual[self.step] = gimbal_actual

        if ref_point is not None:
            self.ref_position[self.step] = ref_point.r_I
            self.ref_velocity[self.step] = ref_point.v_I
            self.ref_quaternion[self.step] = ref_point.q_IB
            self.ref_thrust[self.step] = ref_point.thrust

        self.step += 1

    def log_replan(self, t: float, success: bool):
        """Log a replan event."""
        self.replan_times.append(t)
        self.replan_success.append(success)

    def trim(self):
        """Trim arrays to actual logged steps."""
        self.time = self.time[:self.step]
        self.true_state = self.true_state[:self.step]
        self.nav_state = self.nav_state[:self.step]
        self.thrust_cmd = self.thrust_cmd[:self.step]
        self.gimbal_cmd = self.gimbal_cmd[:self.step]
        self.thrust_actual = self.thrust_actual[:self.step]
        self.gimbal_actual = self.gimbal_actual[:self.step]
        self.ref_position = self.ref_position[:self.step]
        self.ref_velocity = self.ref_velocity[:self.step]
        self.ref_quaternion = self.ref_quaternion[:self.step]
        self.ref_thrust = self.ref_thrust[:self.step]


class MultiRateScheduler:
    """
    Multi-rate scheduler for closed-loop GNC simulation.

    Manages execution of:
    - Plant dynamics (highest rate)
    - Navigation filter
    - Control law
    - Guidance replanner (lowest rate)
    """

    def __init__(self, config: SchedulerConfig,
                 vehicle: VehicleConfig,
                 environment: EnvironmentConfig,
                 guidance_config: GuidanceConfig,
                 control_config: ControlConfig,
                 sensor_config: SensorConfig,
                 sim_config: SimConfig):
        self.config = config
        self.vehicle = vehicle
        self.environment = environment
        self.guidance_config = guidance_config
        self.control_config = control_config
        self.sensor_config = sensor_config
        self.sim_config = sim_config

        # Time steps
        self.dt_plant = config.dt_plant
        self.dt_nav = config.dt_nav
        self.dt_control = config.dt_control
        self.dt_guidance = config.dt_guidance
        self.t_final = config.t_final

        # Steps per cycle
        self.plant_steps_per_nav = int(self.dt_nav / self.dt_plant)
        self.plant_steps_per_control = int(self.dt_control / self.dt_plant)
        self.plant_steps_per_guidance = int(self.dt_guidance / self.dt_plant)
        self.plant_steps_per_log = int(1.0 / config.log_rate / self.dt_plant)

        # Validate rates are integer multiples
        assert abs(self.dt_nav / self.dt_plant - self.plant_steps_per_nav) < 1e-9
        assert abs(self.dt_control / self.dt_plant - self.plant_steps_per_control) < 1e-9
        assert abs(self.dt_guidance / self.dt_plant - self.plant_steps_per_guidance) < 1e-9

        # Components
        self.atmosphere = create_atmosphere(environment)
        self.actuators = create_actuators(vehicle)

        # TV-LQR controller (new cascaded architecture)
        tvlqr_config = TVLQRConfig(
            Q_pos=control_config.Q_pos,
            Q_vel=control_config.Q_vel,
            Kp_gimbal=control_config.Kp_att,
            Kd_gimbal=control_config.Kd_att,
            R_thrust=control_config.R_thrust,
            R_thrust_vec=control_config.R_gimbal,
            control_rate=control_config.control_rate,
        )
        self.controller = TVLQR(tvlqr_config, vehicle, control_config, sim_config)

        # Guidance replanner
        replan_config = ReplanConfig(
            replan_rate=guidance_config.replan_rate,
            N_nodes_initial=guidance_config.N_nodes_initial,
            N_nodes_replan=guidance_config.N_nodes,
            max_iters_cold=guidance_config.max_iters_cold,
            max_iters_warm=guidance_config.max_iters_warm,
            trust_region_initial=guidance_config.trust_region_initial,
            trust_region_min=guidance_config.trust_region_min,
            virtual_control_weight=guidance_config.virtual_control_weight,
        )
        self.replanner = GuidanceReplanner(replan_config, vehicle, environment, guidance_config)

        # MEKF navigation - convert to float for YAML-loaded configs
        mekf_config = MEKFConfig(
            accel_noise=float(sensor_config.accel_noise),
            gyro_noise=float(sensor_config.gyro_noise),
            accel_bias_rw=float(sensor_config.accel_bias_rw),
            gyro_bias_rw=float(sensor_config.gyro_bias_rw),
            gnss_pos_noise=float(sensor_config.gnss_pos_noise),
            gnss_vel_noise=float(sensor_config.gnss_vel_noise),
            radar_noise=float(sensor_config.radar_noise),
            imu_rate=float(sensor_config.imu_rate),
            gnss_rate=float(sensor_config.gnss_rate),
            radar_rate=float(sensor_config.radar_rate),
            g=float(environment.g),
        )
        self.nav_filter = MEKF(mekf_config, vehicle)

        # State
        self.true_state = None
        self.plant_step = 0

    def initialize(self, initial_state: np.ndarray = None):
        """Initialize simulation state."""
        if initial_state is None:
            initial_state = make_initial_state(
                altitude=self.config.init_altitude,
                downrange=self.config.init_downrange,
                velocity=self.config.init_velocity,
                attitude_deg=self.config.init_attitude_deg,
                omega=self.config.init_omega,
            )
        self.true_state = initial_state.copy()

        # Initialize navigation filter with true state + noise
        nav_pos = self.true_state[IDX_POS] + np.random.randn(3) * 10.0
        nav_vel = self.true_state[IDX_VEL] + np.random.randn(3) * 1.0
        nav_quat = self.true_state[IDX_QUAT]
        self.nav_filter.initialize(
            pos=nav_pos,
            vel=nav_vel,
            quat=nav_quat,
            mass=self.vehicle.mass_wet,
        )

        # Reset actuators
        self.actuators.reset(
            thrust_init=self.vehicle.thrust_min,
            gimbal_init=np.zeros(3)
        )

        self.plant_step = 0

    def run(self, log: SimulationLog = None) -> SimulationLog:
        """
        Run the closed-loop simulation.

        Args:
            log: Optional SimulationLog to record results

        Returns:
            SimulationLog with results
        """
        if log is None:
            max_steps = int(self.t_final / self.dt_plant) + 1
            log = SimulationLog(max_steps)

        # Initial guidance plan
        nav_state = self.nav_filter.get_state()
        replan_result = self.replanner.replan(0.0, nav_state)
        if replan_result['success']:
            self.controller.set_reference_trajectory(self.replanner.current_trajectory)
            log.log_replan(0.0, True)
        else:
            log.log_replan(0.0, False)

        # Get initial reference
        ref_point = self.replanner.get_reference(0.0)

        # Log initial state
        log.log_step(0.0, self.true_state, nav_state,
                     self.vehicle.thrust_min / self.vehicle.thrust_max, np.zeros(3),
                     self.vehicle.thrust_min, np.zeros(3), ref_point)

        # Simulation loop
        t = 0.0
        next_nav_time = self.dt_nav
        next_control_time = self.dt_control
        next_guidance_time = self.dt_guidance
        next_log_time = 1.0 / self.config.log_rate

        thrust_cmd = self.vehicle.thrust_min / self.vehicle.thrust_max
        gimbal_cmd = np.zeros(3)

        while t < self.t_final and self.true_state[0] > 0.0:  # While above ground
            # Plant step (500 Hz)
            self._plant_step(thrust_cmd, gimbal_cmd)
            t = self.plant_step * self.dt_plant

            # Navigation update (100 Hz)
            if abs(t - next_nav_time) < self.dt_plant / 2:
                self._nav_step(t)
                next_nav_time += self.dt_nav

            # Control update (50 Hz)
            if abs(t - next_control_time) < self.dt_plant / 2:
                thrust_cmd, gimbal_cmd = self._control_step(t)
                next_control_time += self.dt_control

            # Guidance replan (0.5 Hz)
            if abs(t - next_guidance_time) < self.dt_plant / 2:
                self._guidance_step(t, log)
                next_guidance_time += self.dt_guidance

            # Logging (decimated)
            if abs(t - next_log_time) < self.dt_plant / 2:
                nav_state = self.nav_filter.get_state()
                ref_point = self.replanner.get_reference(t)
                log.log_step(t, self.true_state, nav_state,
                             thrust_cmd, gimbal_cmd,
                             self.actuators.thrust_actual, self.actuators.gimbal_actual,
                             ref_point)
                next_log_time += 1.0 / self.config.log_rate

            # Check for landing
            if self.true_state[0] <= 1.0:  # Within 1m of ground
                break

        # Final log
        nav_state = self.nav_filter.get_state()
        ref_point = self.replanner.get_reference(t)
        log.log_step(t, self.true_state, nav_state,
                     thrust_cmd, gimbal_cmd,
                     self.actuators.thrust_actual, self.actuators.gimbal_actual,
                     ref_point)

        log.trim()
        return log

    def _plant_step(self, thrust_cmd: float, gimbal_cmd: np.ndarray):
        """Single plant dynamics step."""
        # Actuator dynamics
        thrust_actual, gimbal_actual = self.actuators.step(thrust_cmd, gimbal_cmd, self.dt_plant)

        # Atmosphere
        altitude = max(self.true_state[0], 0.0)
        rho = self.atmosphere.get_density(altitude)
        wind = self.atmosphere.get_wind(altitude)

        # Rigid body dynamics (RK4 step)
        control_input = np.array([thrust_cmd, gimbal_cmd[0], gimbal_cmd[1], gimbal_cmd[2]])
        from ..core.integrator import rk4_step_6dof
        from ..dynamics.rigid_body_6dof import rigid_body_ode_numba

        # Pack vehicle data for numba ODE
        vehicle_data = (
            self.vehicle.mass_wet, self.vehicle.mass_dry, self.vehicle.Isp,
            self.vehicle.thrust_max, self.vehicle.thrust_min,
            np.array(self.vehicle.engine_offset),
            np.array(self.vehicle.inertia_wet), np.array(self.vehicle.inertia_dry),
            self.vehicle.S_ref, np.array(self.vehicle.C_A), np.array(self.vehicle.cp_offset)
        )
        env_data = (self.environment.g,)

        self.true_state = rk4_step_6dof(
            rigid_body_ode_numba,
            self.true_state, control_input, self.dt_plant, t=self.plant_step * self.dt_plant,
            vehicle=self.vehicle, env=self.environment,
            atmosphere_rho=rho, wind_vel=wind,
            thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
        )

        self.plant_step += 1

    def _nav_step(self, t: float):
        """Navigation filter step."""
        # Simulate IMU measurements from true state
        from ..dynamics.rigid_body_6dof import rigid_body_ode

        # Compute true acceleration and angular velocity
        # Use current true state and control to get derivatives
        control_input = np.array([
            self.actuators.thrust_actual / self.vehicle.thrust_max,
            self.actuators.gimbal_actual[0],
            self.actuators.gimbal_actual[1],
            self.actuators.gimbal_actual[2],
        ])

        altitude = max(self.true_state[0], 0.0)
        rho = self.atmosphere.get_density(altitude)
        wind = self.atmosphere.get_wind(altitude)

        xdot = rigid_body_ode(self.true_state, control_input, t,
                               self.vehicle, self.environment,
                               rho, wind,
                               self.actuators.thrust_actual,
                               self.actuators.gimbal_actual)

        # True specific force in body frame
        q = self.true_state[IDX_QUAT]
        C_IB = quat_to_dcm(q)
        a_I = xdot[IDX_VEL]
        g_vec = np.array([-self.environment.g, 0.0, 0.0])
        accel_true_B = C_IB.T @ (a_I - g_vec)

        # True angular velocity in body frame
        omega_true_B = self.true_state[IDX_OMEGA]

        # Add sensor noise
        accel_meas = accel_true_B + np.random.randn(3) * self.sensor_config.accel_noise * np.sqrt(self.sensor_config.imu_rate)
        gyro_meas = omega_true_B + np.random.randn(3) * self.sensor_config.gyro_noise * np.sqrt(self.sensor_config.imu_rate)

        # IMU propagation
        self.nav_filter.predict_imu(accel_meas, gyro_meas, self.dt_nav)

        # GNSS update (5 Hz - every 2 nav steps)
        if int(t * self.sensor_config.gnss_rate) % 1 == 0:
            # Simulate GNSS measurement
            pos_meas = self.true_state[IDX_POS] + np.random.randn(3) * self.sensor_config.gnss_pos_noise
            vel_meas = self.true_state[IDX_VEL] + np.random.randn(3) * self.sensor_config.gnss_vel_noise
            self.nav_filter.update_gnss(pos_meas, vel_meas)

        # Radar altimeter update (20 Hz - every 5 nav steps)
        if int(t * self.sensor_config.radar_rate) % 1 == 0:
            alt_meas = self.true_state[0] + np.random.randn() * self.sensor_config.radar_noise
            self.nav_filter.update_radar(max(alt_meas, 0.0))

    def _control_step(self, t: float) -> tuple:
        """Control law step."""
        nav_state = self.nav_filter.get_state()
        thrust_cmd, gimbal_cmd = self.controller.compute_control(
            self.true_state, t, nav_state
        )
        return thrust_cmd, gimbal_cmd

    def _guidance_step(self, t: float, log: SimulationLog):
        """Guidance replan step."""
        nav_state = self.nav_filter.get_state()
        result = self.replanner.replan(t, nav_state)

        if result['success']:
            self.controller.set_reference_trajectory(self.replanner.current_trajectory)
            log.log_replan(t, True)
        else:
            log.log_replan(t, False)


def run_closed_loop_simulation(config_path: str = None,
                               seed: int = 42,
                               config: SchedulerConfig = None) -> SimulationLog:
    """
    Run a complete closed-loop simulation.

    Args:
        config_path: Path to vehicle config YAML
        seed: Random seed
        config: Optional SchedulerConfig (overrides config_path)

    Returns:
        SimulationLog with results
    """
    from ..core.config import load_config

    np.random.seed(seed)

    if config is None:
        if config_path is None:
            config_path = "configs/vehicle.yaml"
        full_config = load_config(config_path)
        config = SchedulerConfig(
            dt_plant=full_config.sim.dt_plant,
            dt_nav=full_config.sim.dt_nav,
            dt_control=full_config.sim.dt_control,
            dt_guidance=full_config.sim.dt_guidance,
            t_final=full_config.sim.t_final,
            log_rate=full_config.sim.log_rate,
        )
        vehicle = full_config.vehicle
        environment = full_config.environment
        guidance = full_config.guidance
        control = full_config.control
        sensors = full_config.sensors
        sim = full_config.sim
    else:
        full_config = load_config(config_path or "configs/vehicle.yaml")
        vehicle = full_config.vehicle
        environment = full_config.environment
        guidance = full_config.guidance
        control = full_config.control
        sensors = full_config.sensors
        sim = full_config.sim

    scheduler = MultiRateScheduler(config, vehicle, environment, guidance, control, sensors, sim)
    scheduler.initialize()

    max_steps = int(config.t_final / config.dt_plant) + 100
    log = SimulationLog(max_steps)

    return scheduler.run(log)