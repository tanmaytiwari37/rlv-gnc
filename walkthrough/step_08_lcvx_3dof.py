#!/usr/bin/env python
"""
STEP 08: LCvx 3-DOF Guidance Standalone
========================================

What we are checking: Solve the 3-DOF LCvx powered descent problem standalone
(no closed loop). Print solver status, final time, fuel used, max thrust
constraint violation (losslessness), and constraint margins. Save trajectory plots.

Why it matters for landing a rocket: 3-DOF LCvx is the fast convex guidance
that provides initial guess for 6-DOF SCvx. If it fails, SCvx starts from a
bad guess and likely fails too.

Key equations:
- Lossless convexification: ||u|| <= sigma  <->  ||u||^2 <= sigma^2 (SOC)
- Glide slope: r_z >= tan(γ) * sqrt(r_x^2 + r_y^2)
- Tilt: ||q_vec|| <= sin(θ_max/2) (MRP constraint)
- Dynamics: r' = v, v' = u/m + g, m' = -alpha*||u||
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS
)

# Project imports
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, GuidanceConfig, load_config
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state


def main() -> int:
    print_banner(
        8, "LCvX 3-DOF Guidance Standalone",
        "Solve 3-DOF powered descent convex problem offline",
        "3-DOF LCvx provides initial guess for 6-DOF SCvx; failure cascades",
        "Lossless: ||u|| <= sigma; Glide slope: z >= tan(γ)*|r_xy|; Dynamics: v' = u/m + g"
    )

    all_passed = True

    # Load config from YAML file (project root)
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    env = cfg.environment
    guidance_cfg = cfg.guidance

    # LCvx config
    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=getattr(guidance_cfg, 'N_nodes_initial', 30),
        max_iters=getattr(guidance_cfg, 'max_iters_cold', 15),
        trust_region_initial=getattr(guidance_cfg, 'trust_region_initial', 1.0),
        trust_region_min=getattr(guidance_cfg, 'trust_region_min', 0.01),
        virtual_control_weight=getattr(guidance_cfg, 'virtual_control_weight', 1e3),
        glide_slope_angle_deg=getattr(guidance_cfg, 'glide_slope_angle_deg', 70.0),
        max_tilt_deg=getattr(guidance_cfg, 'max_tilt_deg', 30.0),
        solver="CLARABEL",
        verbose=False,
    )

    # Initial state from config
    sim = cfg.sim
    init_alt = getattr(sim, 'init_altitude', 1000.0)
    init_downrange = getattr(sim, 'init_downrange', 300.0)
    init_vel = np.array(getattr(sim, 'init_velocity', [-50.0, 0.0, -10.0]))
    init_att = np.array(getattr(sim, 'init_attitude_deg', [0.0, 0.0, 0.0]))

    # UEN frame: x=Up, y=East (crossrange), z=North (downrange)
    # Downrange is along +z (North)
    r0 = np.array([init_alt, 0.0, init_downrange])
    v0 = init_vel
    m0 = vehicle.mass_wet

    print(f"\n  Initial conditions:")
    print(f"    r0 = {r0} m")
    print(f"    v0 = {v0} m/s")
    print(f"    m0 = {m0:.1f} kg")

    # Target state (landing pad)
    r_target = np.array([0.0, 0.0, 0.0])
    v_target = np.array([0.0, 0.0, 0.0])

    # Estimate time-to-go
    t_go_est = 30.0  # seconds

    # --- Solve ---
    print("\n  1. Solving LCvx 3-DOF problem...")
    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    result = lcvx.solve(r0, v0, m0, r_target, v_target, t_go_est)

    solver_status = result.get("success", False)
    time_nodes = result.get("time_nodes", np.array([0.0]))
    tf = time_nodes[-1] if len(time_nodes) > 0 else 0.0
    trajectory = result.get("trajectory")
    fuel_used = result.get("fuel_used", 0.0)

    print(f"    Solver status: {'SUCCESS' if solver_status else 'FAILED'}")
    print(f"    Final time: {tf:.2f} s")
    print(f"    Fuel used: {fuel_used:.1f} kg")
    print(f"    Propellant available: {vehicle.mass_wet - vehicle.mass_dry:.1f} kg")

    print_result("Solver succeeded", solver_status, True)
    if not solver_status:
        all_passed = False
        print_fail_causes([
            "configs/vehicle.yaml: Initial conditions infeasible for constraints",
            "rlv_gnc/guidance/lcvx_3dof.py: Problem formulation error",
            "Glide slope too steep, tilt too tight, or thrust bounds wrong",
            "Try increasing tf_max or relaxing constraints"
        ])

    if solver_status and trajectory is not None:
        # --- 2. Losslessness check ---
        print("\n  2. Losslessness Check (||u|| <= sigma):")
        thrust_profile = trajectory.thrust  # Should be ||u||
        sigma_profile = trajectory.sigma   # Slack variable

        max_violation = np.max(thrust_profile - sigma_profile)
        max_rel_violation = np.max((thrust_profile - sigma_profile) / (sigma_profile + 1e-12))
        print(f"    max(||u|| - sigma) = {max_violation:.3f} N")
        print(f"    max relative violation = {max_rel_violation:.3e}")

        print_result("Lossless (no violation)", max_violation, 0.0, tol=1.0, unit="N")
        if max_violation > 1.0:
            all_passed = False
            print_fail_causes([
                "rlv_gnc/guidance/lcvx_3dof.py: SOC constraint not enforced",
                "Solver tolerance too loose"
            ])

        # --- 3. Constraint margins ---
        print("\n  3. Constraint Margins:")
        # Glide slope
        pos = trajectory.position  # (3, N)
        z = pos[0, :]
        r_xy = np.sqrt(pos[1, :]**2 + pos[2, :]**2)
        glide_slope_rad = np.radians(lcvx_cfg.glide_slope)
        min_glide = np.min(z / (r_xy + 1e-12) - np.tan(glide_slope_rad))
        print(f"    Glide slope margin: {np.degrees(np.arctan(min_glide + np.tan(glide_slope_rad))) - lcvx_cfg.glide_slope:.2f} deg")

        # Tilt (from thrust vector)
        thrust_vec = trajectory.thrust_vector  # (3, N) if available
        if thrust_vec is not None:
            thrust_mag = np.linalg.norm(thrust_vec, axis=0)
            cos_tilt = thrust_vec[0, :] / (thrust_mag + 1e-12)
            tilt = np.degrees(np.arccos(np.clip(cos_tilt, -1, 1)))
            max_tilt = np.max(tilt)
            tilt_margin = lcvx_cfg.max_tilt - max_tilt
            print(f"    Max tilt: {max_tilt:.2f} deg (limit {lcvx_cfg.max_tilt} deg), margin={tilt_margin:.2f} deg")

        # Thrust bounds
        min_thrust = np.min(thrust_profile)
        max_thrust = np.max(thrust_profile)
        print(f"    Thrust range: [{min_thrust:.1f}, {max_thrust:.1f}] N (limits [{lcvx_cfg.min_thrust:.1f}, {lcvx_cfg.max_thrust:.1f}])")

        # --- 4. Save trajectory plots ---
        print("\n  4. Saving LCvx trajectory plots...")
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("LCvX 3-DOF Trajectory")

        t_traj = trajectory.time
        N = len(t_traj)

        # 3D trajectory
        ax = axes[0, 0]
        ax.plot(pos[1, :], pos[0, :], 'b-', linewidth=2)
        ax.plot([0], [0], 'r*', markersize=15, label='Target')
        ax.plot([pos[1, 0]], [pos[0, 0]], 'go', markersize=10, label='Start')
        ax.set_xlabel('Downrange [m]')
        ax.set_ylabel('Altitude [m]')
        ax.set_title('Vertical Plane Trajectory')
        ax.axis('equal')
        ax.legend()
        ax.grid(True)

        # Altitude vs time
        ax = axes[0, 1]
        ax.plot(t_traj, z, 'b-')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Altitude [m]')
        ax.set_title('Altitude vs Time')
        ax.grid(True)

        # Speed vs time
        ax = axes[0, 2]
        vel = trajectory.velocity
        speed = np.linalg.norm(vel, axis=0)
        ax.plot(t_traj, speed, 'r-')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Speed [m/s]')
        ax.set_title('Speed vs Time')
        ax.grid(True)

        # Thrust vs time
        ax = axes[1, 0]
        ax.plot(t_traj, thrust_profile, 'g-', label='||u||')
        ax.plot(t_traj, sigma_profile, 'k--', label='sigma')
        ax.axhline(lcvx_cfg.max_thrust, color='r', linestyle=':', label='T_max')
        ax.axhline(lcvx_cfg.min_thrust, color='r', linestyle=':', label='T_min')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Thrust [N]')
        ax.set_title('Thrust Profile')
        ax.legend()
        ax.grid(True)

        # Mass vs time
        ax = axes[1, 1]
        ax.plot(t_traj, trajectory.mass, 'm-')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Mass [kg]')
        ax.set_title('Mass vs Time')
        ax.grid(True)

        # Losslessness
        ax = axes[1, 2]
        violation = thrust_profile - sigma_profile
        ax.plot(t_traj, violation, 'r-')
        ax.axhline(0, color='k', linestyle='--')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('||u|| - sigma [N]')
        ax.set_title('Losslessness Violation (should be <= 0)')
        ax.grid(True)

        plt.tight_layout()
        save_plot(fig, "step_08_lcvx_3dof.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - LCvx 3-DOF solved successfully")
        return 0
    else:
        print("  OVERALL: FAIL - LCvx 3-DOF failed or constraints violated")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())