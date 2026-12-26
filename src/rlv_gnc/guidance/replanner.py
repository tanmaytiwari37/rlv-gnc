"""
Guidance Replanner

Handles periodic re-planning for closed-loop guidance.

Re-solves the 3-DOF LCvx problem from the current state to the fixed landing
gate (r = [10, 0, 0] m, v = [-0.75, 0, 0] m/s, UEN) and hands the updated
reference trajectory to the controller.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.config import EnvironmentConfig, GuidanceConfig, VehicleConfig
from .lcvx_3dof import LCvX3DOFConfig, solve_lcvx_3dof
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
    min_time_to_go: float = 8.0        # Minimum t_go for a replan [s]
    max_time_to_go: float = 60.0       # Maximum t_go [s]
    t_f_original: float = 42.0         # Original LCvX final time [s]
    solver_time_limit: float = 1.0     # Solver wall-clock time limit [s]


class GuidanceReplanner:
    """
    Guidance replanner for closed-loop operation.

    Each call to :meth:`replan` re-solves LCvx from the given state to the
    landing gate. The first solve uses the cold config; subsequent solves use
    the warm config (fewer nodes and iterations). The SOCP solver has no
    explicit initial-point input, so "warm start" means the warm solver config
    plus keeping the previous trajectory as fallback.

    If a solve fails or exceeds the solver time limit, the previous reference
    trajectory is returned unchanged (fallback path).
    """

    # Landing gate (UEN: x = Up)
    GATE_R = np.array([10.0, 0.0, 0.0])
    GATE_V = np.array([-0.75, 0.0, 0.0])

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
            max_omega_deg_s=guidance.max_omega_deg_s,
            solver="CLARABEL", verbose=False,
        )

        self.replan_config = LCvX3DOFConfig(
            N_nodes=config.N_nodes_replan,
            max_iters=config.max_iters_warm,
            trust_region_initial=config.trust_region_initial,
            trust_region_min=config.trust_region_min,
            virtual_control_weight=config.virtual_control_weight,
            glide_slope_angle_deg=guidance.glide_slope_angle_deg,
            max_tilt_deg=guidance.max_tilt_deg,
            max_omega_deg_s=guidance.max_omega_deg_s,
            solver="CLARABEL", verbose=False,
        )

        self.current_trajectory: Trajectory | None = None
        self.last_replan_time: float = -1e9
        self.solve_count: int = 0

    def replan(self, r: np.ndarray, v: np.ndarray, m: float,
               t_now: float,
               u0_cmd: np.ndarray | None = None) -> dict[str, Any]:
        """
        Re-solve LCvx from the given state to the landing gate.

        Args:
            r: Current position [m] (UEN, 3,)
            v: Current velocity [m/s] (3,)
            m: Current mass [kg]
            t_now: Current simulation time [s]
            u0_cmd: Optional commanded thrust acceleration [m/s^2, (3,)] (inertial).
                When provided, the first control node of the re-solved reference is
                pinned to it, so the new reference starts from the thrust already
                being commanded and does not jump at the re-plan instant.

        Returns:
            Dict with:
                success: bool - True if a new solution was found within the
                    solver time limit
                trajectory: Trajectory | None - new reference on success,
                    previous reference on failure/timeout (None if none exists)
                solve_time: float - solver wall time [s]
                t_go: float - time-to-go used [s]
                timed_out: bool - True if the solver exceeded the time limit
        """
        r = np.asarray(r, dtype=float).reshape(3)
        v = np.asarray(v, dtype=float).reshape(3)
        m = float(m)

        # Time-to-go: original final time minus now, bounded by limits
        t_go = float(np.clip(self.config.t_f_original - t_now,
                             self.config.min_time_to_go,
                             self.config.max_time_to_go))

        # Warm start: first solve uses the cold config, later solves use the
        # warm config (fewer nodes/iterations).
        use_warm = self.current_trajectory is not None
        lcvx_config = self.replan_config if use_warm else self.initial_config

        start_time = time.perf_counter()
        result = solve_lcvx_3dof(
            r, v, m,
            self.GATE_R, self.GATE_V,
            t_go,
            self.vehicle, self.environment, self.guidance,
            lcvx_config,
            u0=u0_cmd,
        )
        solve_time = time.perf_counter() - start_time

        timed_out = solve_time > self.config.solver_time_limit
        success = bool(result.get("success", False)) and not timed_out

        if success:
            self.current_trajectory = Trajectory.from_lcvx_solution(result)
            self.last_replan_time = t_now
            self.solve_count += 1
            return {
                "success": True,
                "trajectory": self.current_trajectory,
                "solve_time": solve_time,
                "t_go": t_go,
                "timed_out": False,
            }

        # Failure or timeout: keep the previous reference (fallback path)
        return {
            "success": False,
            "trajectory": self.current_trajectory,
            "solve_time": solve_time,
            "t_go": t_go,
            "timed_out": timed_out,
            "error": result.get("error", result.get("status", "failed")),
        }

    def get_reference(self, t: float) -> TrajectoryPoint | None:
        """
        Get reference trajectory point at absolute time t.

        Args:
            t: Time [s] (absolute simulation time)

        Returns:
            TrajectoryPoint or None if no trajectory available
        """
        if self.current_trajectory is None:
            return None

        # Trajectory time is relative to the last replan time
        t_rel = t - self.last_replan_time
        if t_rel < 0 or t_rel > self.current_trajectory.time[-1]:
            return None

        return self.current_trajectory.interpolate(t_rel)

    def get_trajectory(self) -> Trajectory | None:
        """Get current reference trajectory."""
        return self.current_trajectory
