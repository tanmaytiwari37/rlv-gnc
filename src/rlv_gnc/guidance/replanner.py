"""
Guidance Replanner

Handles periodic re-planning for closed-loop guidance.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, Any
from ..core.config import VehicleConfig, EnvironmentConfig, GuidanceConfig, SimConfig
from .lcvx_3dof import LCvX3DOF, LCvX3DOFConfig, solve_lcvx_3dof
from .trajectory import Trajectory, TrajectoryPoint


@dataclass
class ReplanConfig:
    """Configuration for guidance replanner."""
    replan_rate: float = 0.5           # Hz
    N_nodes_initial: int = 40          # Nodes for initial solve
    N_nodes_replan: int = 30           # Nodes for replans
    max_iters_cold: int = 15           # Max iterations for cold start
    max_iters_warm: int = 3            # Max iterations for warm start
    trust_region_initial: float = 1.0
    trust_region_min: float = 0.01
    virtual_control_weight: float = 1e3
    min_time_to_go: float = 5.0        # Minimum t_go for replan [s]
    max_time_to_go: float = 60.0       # Maximum t_go [s]


class GuidanceReplanner:
    """
    Guidance replanner for closed-loop operation.

    Runs at low rate (e.g., 0.5 Hz) to generate updated reference trajectories
    based on current state estimate from navigation.
    """

    def __init__(self, config: ReplanConfig, vehicle: VehicleConfig,
                 environment: EnvironmentConfig, guidance: GuidanceConfig):
        self.config = config
        self.vehicle = vehicle
        self.environment = environment
        self.guidance = guidance

        # LCvx solver configs
        self.initial_config = LCvX3DOFConfig(
            N_nodes=config.N_nodes_initial,
            max_iters=config.max_iters_cold,
            trust_region_initial=config.trust_region_initial,
            trust_region_min=config.trust_region_min,
            virtual_control_weight=config.virtual_control_weight,
            glide_slope_angle_deg=guidance.glide_slope_angle_deg,
            max_tilt_deg=guidance.max_tilt_deg,
        )

        self.replan_config = LCvX3DOFConfig(
            N_nodes=config.N_nodes_replan,
            max_iters=config.max_iters_warm,
            trust_region_initial=config.trust_region_initial,
            trust_region_min=config.trust_region_min,
            virtual_control_weight=config.virtual_control_weight,
            glide_slope_angle_deg=guidance.glide_slope_angle_deg,
            max_tilt_deg=guidance.max_tilt_deg,
        )

        self.current_trajectory: Optional[Trajectory] = None
        self.last_replan_time: float = -1e9
        self.solve_count: int = 0

    def should_replan(self, current_time: float, nav_state: np.ndarray) -> bool:
        """
        Determine if replanning is needed.

        Args:
            current_time: Current simulation time [s]
            nav_state: Navigation state estimate [13] (6-DOF state)

        Returns:
            True if replan should occur
        """
        dt_replan = 1.0 / self.config.replan_rate
        if current_time - self.last_replan_time >= dt_replan:
            # Check if we have enough time-to-go
            altitude = nav_state[0]  # UEN: x is altitude
            if altitude > 10.0:  # Don't replan very close to ground
                return True
        return False

    def estimate_time_to_go(self, nav_state: np.ndarray) -> float:
        """
        Estimate time-to-go based on current state.

        Simple heuristic: altitude / descent_rate + margin
        """
        altitude = max(nav_state[0], 0.0)
        v_down = -min(nav_state[3], -0.1)  # Downward velocity (positive)

        if v_down < 1.0:
            v_down = 1.0

        t_go = altitude / v_down * 1.5  # Add margin
        t_go = np.clip(t_go, self.config.min_time_to_go, self.config.max_time_to_go)
        return float(t_go)

    def replan(self, current_time: float, nav_state: np.ndarray) -> Dict[str, Any]:
        """
        Perform replanning.

        Args:
            current_time: Current time [s]
            nav_state: Navigation state [13] (r_I, v_I, q_IB, omega_B)

        Returns:
            Replan result dict with success, trajectory, solve_time
        """
        # Extract 3-DOF state from 6-DOF nav state
        r_I = nav_state[0:3].copy()
        v_I = nav_state[3:6].copy()
        mass = self.estimate_mass(current_time, nav_state)

        # Target: landing pad at origin, zero velocity
        r_target = np.array([0.0, 0.0, 0.0])
        v_target = np.array([0.0, 0.0, 0.0])

        # Estimate time-to-go
        t_go = self.estimate_time_to_go(nav_state)

        # Choose config
        is_initial = self.solve_count == 0
        lcvx_config = self.initial_config if is_initial else self.replan_config

        # Solve LCvx
        result = solve_lcvx_3dof(
            r_I, v_I, mass,
            r_target, v_target,
            t_go,
            self.vehicle, self.environment, self.guidance,
            lcvx_config
        )

        if result['success']:
            self.current_trajectory = Trajectory.from_lcvx_solution(result)
            self.last_replan_time = current_time
            self.solve_count += 1

        return result

    def estimate_mass(self, current_time: float, nav_state: np.ndarray) -> float:
        """Estimate current mass based on time and thrust history."""
        # Simplified: assume constant mass flow from initial
        # In practice, this would come from navigation filter
        mdot_est = self.vehicle.thrust_max / (self.vehicle.Isp * 9.80665)
        mass = self.vehicle.mass_wet - mdot_est * current_time
        return max(mass, self.vehicle.mass_dry)

    def get_reference(self, t: float) -> Optional[TrajectoryPoint]:
        """
        Get reference trajectory point at time t.

        Args:
            t: Time [s] (absolute simulation time)

        Returns:
            TrajectoryPoint or None if no trajectory available
        """
        if self.current_trajectory is None:
            return None

        # Trajectory time is relative to replan time
        t_rel = t - self.last_replan_time
        if t_rel < 0 or t_rel > self.current_trajectory.time[-1]:
            return None

        return self.current_trajectory.interpolate(t_rel)

    def get_trajectory(self) -> Optional[Trajectory]:
        """Get current reference trajectory."""
        return self.current_trajectory