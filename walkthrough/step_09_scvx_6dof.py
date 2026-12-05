#!/usr/bin/env python
"""
STEP 09: SCvx 6-DOF Guidance Standalone
========================================

What we are checking: Solve 6-DOF SCvx problem offline. Print per-iteration table:
iter, solver status, cost, ||virtual control||_1, trust-region size, max dynamics
defect, solve time. Also print min/max magnitude of every scaled decision variable
(should be ~0.1-10). If first iteration infeasible, auto re-run with constraints
removed one at a time (tilt, glide slope, gimbal, omega_max, T_min) and report
which removal makes it feasible. Then propagate SCvx controls through NONLINEAR
dynamics and report final position/velocity error.

Why it matters for landing a rocket: 6-DOF SCvx is the main guidance algorithm.
If it fails, the rocket has no valid trajectory to follow. Virtual control
magnitude indicates how much the problem was relaxed.

Key equations:
- SCvx: Linearize nonlinear dynamics/convexify non-convex constraints
- Trust region: ||δx||^2 + ||δu||^2 <= Δ^2
- Virtual control: w added to dynamics, penalized in cost
- Lossless: ||u|| <= sigma -> SOC constraint
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS
)

# Project imports
from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, GuidanceConfig, load_config
from rlv_gnc.guidance.scvx_6dof import SCvX6DOF, SCvX6DOFConfig
from rlv_gnc.guidance.lcvx_3dof import solve_lcvx_3dof, LCvX3DOFConfig
from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state, rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA
from rlv_gnc.core.integrator import rk4_step_6dof
from rlv_gnc.dynamics.atmosphere import create_atmosphere
from rlv_gnc.dynamics.actuators import create_actuators


def main() -> int:
    print_banner(
        9, "SCvX 6-DOF Guidance Standalone",
        "Solve 6-DOF SCvx offline. Print iteration table, decision variable scaling, "
        "constraint relaxation test, and nonlinear propagation error",
        "6-DOF SCvx is the primary guidance; failure = no valid trajectory to follow",
        "Trust region: ||δx||^2+||δu||^2<=Δ^2; Virtual control w penalized; Lossless SOC"
    )

    all_passed = True

    # Load config from YAML file (project root)
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    env = cfg.environment
    guidance_cfg = cfg.guidance

    scvx_cfg = SCvX6DOFConfig(
        N_nodes=50,  # More nodes for better discretization
        max_iters=30,
        trust_region_pos_vel=100.0,  # Moderate initial trust region
        trust_region_att_omega=1.0,  # Moderate attitude trust region
        trust_region_shrink=0.95,    # Very slow shrink
        trust_region_grow=1.0,
        glide_slope_angle_deg=getattr(guidance_cfg, 'glide_slope_angle_deg', 70.0),
        max_tilt_deg=getattr(guidance_cfg, 'max_tilt_deg', 30.0),
        max_omega_deg_s=getattr(guidance_cfg, 'max_omega_deg_s', 20.0),
        virtual_control_weight=1e7,  # Very high virtual control weight
        thrust_smooth_weight=10.0,
        converge_tol=1e-4,
    )

    # Initial state
    sim = cfg.sim
    init_alt = getattr(sim, 'init_altitude', 1000.0)
    init_downrange = getattr(sim, 'init_downrange', 1000.0)
    init_vel = np.array(getattr(sim, 'init_velocity', [-50.0, 0.0, -10.0]))
    init_att = np.array(getattr(sim, 'init_attitude_deg', [0.0, 0.0, 0.0]))
    init_omega = np.array(getattr(sim, 'init_omega', [0.0, 0.0, 0.0]))

    state0 = make_initial_state(
        altitude=init_alt,
        downrange=init_downrange,
        velocity=init_vel,
        attitude_deg=init_att,
        omega=init_omega
    )

    print(f"\n  Initial state:")
    print(f"    pos = {state0[IDX_POS]} m")
    print(f"    vel = {state0[IDX_VEL]} m/s")
    print(f"    quat = {state0[IDX_QUAT]}")
    print(f"    omega = {state0[IDX_OMEGA]} rad/s")

    # --- 1. Solve 3-DOF LCvx for warm start and t_go estimate ---
    print("\n  1. Solving 3-DOF LCvx for warm start...")
    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=getattr(guidance_cfg, 'N_nodes_initial', 40),
        max_iters=getattr(guidance_cfg, 'max_iters_cold', 15),
        trust_region_initial=getattr(guidance_cfg, 'trust_region_initial', 1.0),
        trust_region_min=getattr(guidance_cfg, 'trust_region_min', 0.01),
        virtual_control_weight=getattr(guidance_cfg, 'virtual_control_weight', 1e3),
        glide_slope_angle_deg=getattr(guidance_cfg, 'glide_slope_angle_deg', 70.0),
        max_tilt_deg=getattr(guidance_cfg, 'max_tilt_deg', 30.0),
        solver="CLARABEL",
        verbose=False,
    )

    r0_3dof = state0[IDX_POS]
    v0_3dof = state0[IDX_VEL]
    m0 = vehicle.mass_wet
    r_target = np.array([0.0, 0.0, 0.0])
    v_target = np.array([0.0, 0.0, 0.0])

    lcvx_result = solve_lcvx_3dof(r0_3dof, v0_3dof, m0, r_target, v_target, 40.0,
                                   vehicle, env, guidance_cfg, config=lcvx_cfg)

    if not lcvx_result.get("success", False):
        print("    3-DOF LCvx failed - using cold start for 6-DOF")
        lcvx_result = None
        t_go = 40.0
    else:
        # Use LCvx final time as t_go estimate
        t_go = lcvx_result.get("tf", 40.0)
        print(f"    3-DOF LCvx success: t_go={t_go:.2f}s, fuel={lcvx_result.get('fuel_used', 0):.1f}kg")

    # --- 2. Solve SCvX 6-DOF ---
    print("\n  2. Solving SCvX 6-DOF (warm start from 3-DOF)...")
    scvx = SCvX6DOF(scvx_cfg, vehicle, env, guidance_cfg)

    q_target = np.array([1.0, 0.0, 0.0, 0.0])
    omega_target = np.array([0.0, 0.0, 0.0])

    result = scvx.solve(
        state0[IDX_POS], state0[IDX_VEL], state0[IDX_QUAT], state0[IDX_OMEGA],
        vehicle.mass_wet,
        r_target, v_target, q_target, omega_target,
        t_go,
        lcvx_result=lcvx_result
    )

    success = result.get("success", False)
    trajectory = result  # The result dict contains the trajectory data directly
    iterations = result.get("iterations", [])

    print(f"    Overall success: {'YES' if success else 'NO'}")

    if not success:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/guidance/scvx_6dof.py: SCvX solver failed",
            "Check initial guess, constraints, or trust region settings",
            "Virtual control may be too large or problem infeasible"
        ])

    # Iteration table
    if iterations:
        print("\n  3. Iteration History:")
        print(f"    {'Iter':>4} {'Status':>8} {'Cost':>12} {'||w||_1':>10} {'Δ_pv':>8} {'Δ_ao':>8} {'Defect':>10} {'Time(s)':>8}")
        for it in iterations:
            tr_pv = it.get('trust_region_pv', it.get('trust_region', 0))
            tr_ao = it.get('trust_region_ao', 0)
            print(f"    {it.get('iter',0):4d} {it.get('status','?'):>8} "
                  f"{it.get('cost',0):12.3f} {it.get('virt_control',0):10.3f} "
                  f"{tr_pv:8.3f} {tr_ao:8.3f} {it.get('max_defect',0):10.3e} "
                  f"{it.get('solve_time',0):8.3f}")

        # Check virtual control convergence
        final_virt = iterations[-1].get('virt_control', float('inf'))
        print(f"\n    Final ||virtual_control||_1 = {final_virt:.3f}")
        print_result("Virtual control small", final_virt, 0.0, tol=10.0, unit="")
        if final_virt > 10.0:
            all_passed = False
            print_warn("Virtual control", f"Large ({final_virt:.1f}) = problem heavily relaxed")

    # --- 4. Decision variable scaling ---
    print("\n  4. Decision Variable Scaling (should be ~0.1-10):")
    if trajectory is not None:
        # Get scaled variables from SCvx
        vars_dict = trajectory.get_scaled_variables() if hasattr(trajectory, 'get_scaled_variables') else {}
        if vars_dict:
            for name, vals in vars_dict.items():
                vmin, vmax = np.min(vals), np.max(vals)
                print(f"    {name:20s}: min={vmin:8.3f}, max={vmax:8.3f}, "
                      f"{'OK' if (0.1 <= vmax <= 10 and vmin >= -10) else 'SCALED!'}")
        else:
            # Check raw trajectory arrays
            print("    Checking raw trajectory arrays:")
            for attr in ['position', 'velocity', 'quaternion', 'omega', 'thrust', 'gimbal', 'mass']:
                if hasattr(trajectory, attr):
                    vals = getattr(trajectory, attr)
                    vmin, vmax = np.min(vals), np.max(vals)
                    print(f"    {attr:20s}: min={vmin:8.3f}, max={vmax:8.3f}")

    # --- 4. Constraint relaxation test (if failed) ---
    if not success:
        print("\n  4. Constraint Relaxation Test (auto):")
        constraints_to_test = [
            ("tilt", {"max_tilt_deg": 180.0}),
            ("glide_slope", {"glide_slope_angle_deg": 0.1}),
            ("gimbal", {}),  # gimbal limit not in config
            ("omega", {"max_omega_deg_s": 10.0}),
            ("T_min", {}),  # min_thrust not in config
        ]

        for name, relax in constraints_to_test:
            test_cfg = SCvX6DOFConfig(**{**scvx_cfg.__dict__, **relax})
            test_scvx = SCvX6DOF(test_cfg, vehicle, env, guidance_cfg)
            test_result = test_scvx.solve(
                state0[IDX_POS], state0[IDX_VEL], state0[IDX_QUAT], state0[IDX_OMEGA],
                vehicle.mass_wet,
                r_target, v_target, q_target, omega_target,
                t_go
            )
            if test_result.get("success", False):
                print(f"    RELAXING {name.upper()} -> FEASIBLE!")
                all_passed = False  # Original problem infeasible
            else:
                print(f"    Relaxing {name} -> still infeasible")

    # --- 5. Nonlinear propagation of SCvx controls ---
    if trajectory is not None:
        print("\n  5. Nonlinear Propagation of SCvX Controls:")
        atmosphere = create_atmosphere(env)
        actuators = create_actuators(vehicle)

        # Get control profile from trajectory
        t_traj = trajectory.get("time_nodes", np.array([0.0]))
        thrust_traj = trajectory.get("thrust", np.zeros((3, 1)))  # N, shape (3, N)
        quat_traj = trajectory.get("quaternion", np.zeros((4, 1)))

        # Compute gimbal from thrust direction and attitude
        # Thrust in body frame is along +x axis
        # Gimbal needed to align body x with thrust vector in inertial frame
        N_nodes = thrust_traj.shape[1] if thrust_traj.ndim > 1 else 1
        gimbal_traj = np.zeros((3, N_nodes))
        for k in range(N_nodes):
            T_vec = thrust_traj[:, k] if thrust_traj.ndim > 1 else thrust_traj
            T_mag = np.linalg.norm(T_vec)
            if T_mag > 1e-3:
                # Thrust direction in inertial frame
                thrust_dir_I = T_vec / T_mag
                # Body x-axis in inertial frame from quaternion
                q = quat_traj[:, k] if quat_traj.ndim > 1 else quat_traj
                from rlv_gnc.core.quaternion import quat_to_dcm
                C_IB = quat_to_dcm(q)
                x_body_I = C_IB[:, 0]  # First column is body x in inertial frame
                # Gimbal angles: small angle approx
                # thrust_dir_I = C_IB @ [1, 0, 0] + gimbal corrections
                # For small angles: thrust_dir_I ≈ x_body_I + [0, -gimbal_z, gimbal_y] (for body x forward)
                # So gimbal_y ≈ thrust_dir_I[2], gimbal_z ≈ -thrust_dir_I[1]
                # pitch = asin(-thrust_dir_B[2]) ≈ thrust_dir_I[2] in body frame
                thrust_dir_B = C_IB.T @ thrust_dir_I
                gimbal_traj[0, k] = 0.0  # roll gimbal (not used)
                gimbal_traj[1, k] = np.arcsin(np.clip(-thrust_dir_B[2], -1, 1))  # pitch
                gimbal_traj[2, k] = np.arcsin(np.clip(thrust_dir_B[1], -1, 1))   # yaw
            else:
                gimbal_traj[:, k] = 0.0

        # Interpolate to plant time steps
        dt_plant = getattr(cfg.sim, 'dt_plant', 0.002)
        t_final = t_traj[-1] if len(t_traj) > 1 else 30.0
        steps = int(t_final / dt_plant) + 1

        state = state0.copy()
        positions = []
        velocities = []

        # Thrust is defined at N control intervals (between time nodes)
        # Time nodes: t_traj[0] ... t_traj[N] (N+1 points)
        # Thrust: thrust_traj[:, 0] ... thrust_traj[:, N-1] (N points)
        # Use time at mid-point of each interval for thrust interpolation
        t_thrust = (t_traj[:-1] + t_traj[1:]) / 2 if len(t_traj) > 1 else np.array([0.0])

        for i in range(steps):
            t = i * dt_plant
            if t > t_final:
                break

            # Interpolate thrust and gimbal using thrust time grid
            idx = np.searchsorted(t_thrust, t)
            idx = min(idx, len(t_thrust) - 1)
            thrust = thrust_traj[:, idx] if thrust_traj.ndim > 1 else thrust_traj
            gimbal = gimbal_traj[:, idx] if gimbal_traj.ndim > 1 else gimbal_traj

            # Convert to control input (throttle fraction, gimbal rad)
            thrust_mag = np.linalg.norm(thrust)
            throttle = thrust_mag / vehicle.thrust_max if vehicle.thrust_max > 0 else 0.0
            control = np.array([throttle, gimbal[0], gimbal[1], gimbal[2]])

            # Step dynamics
            alt = max(state[IDX_POS][0], 0.0)
            rho = atmosphere.get_density(alt)
            wind = atmosphere.get_wind(alt)
            thrust_actual, gimbal_actual = actuators.step(control[0], control[1:4], dt_plant)

            state = rk4_step_6dof(
                rigid_body_ode, state, control, dt_plant, t=t,
                vehicle=vehicle, env=env, atmosphere_rho=rho, wind_vel=wind,
                thrust_actual=thrust_actual, gimbal_actual=gimbal_actual
            )

            positions.append(state[IDX_POS].copy())
            velocities.append(state[IDX_VEL].copy())

        # Final error
        pos_final = state[IDX_POS]
        vel_final = state[IDX_VEL]
        pos_target = np.array([0.0, 0.0, 0.0])
        vel_target = np.array([0.0, 0.0, 0.0])

        pos_error = np.linalg.norm(pos_final - pos_target)
        vel_error = np.linalg.norm(vel_final - vel_target)

        print(f"    Final position: {pos_final}")
        print(f"    Final velocity: {vel_final}")
        print(f"    Position error: {pos_error:.2f} m")
        print(f"    Velocity error: {vel_error:.2f} m/s")

        print_result("Position error < 10m", pos_error, 0.0, tol=10.0, unit="m")
        print_result("Velocity error < 1m/s", vel_error, 0.0, tol=1.0, unit="m/s")

        if pos_error > 10.0 or vel_error > 1.0:
            all_passed = False
            print_fail_causes([
                "rlv_gnc/guidance/scvx_6dof.py: Linearization error too large",
                "Trust region too large or virtual control not penalized enough",
                "FOH discretization mismatch with RK4 integration"
            ])

        # --- 6. Save SCvX plots ---
        print("\n  6. Saving SCvX plots...")
        fig, axes = plt.subplots(3, 3, figsize=(15, 14))
        fig.suptitle("SCvX 6-DOF Trajectory & Nonlinear Propagation")

        pos_traj = trajectory.get("position", np.zeros((3, 1)))
        vel_traj = trajectory.get("velocity", np.zeros((3, 1)))
        quat_traj = trajectory.get("quaternion", np.zeros((4, 1)))
        omega_traj = trajectory.get("omega", np.zeros((3, 1)))
        thrust_traj = trajectory.get("thrust", np.zeros((3, 1)))
        mass_traj = trajectory.get("mass", np.zeros(1))
        t_traj = trajectory.get("time_nodes", np.array([0.0]))

        # Recompute gimbal for plotting
        N_nodes = thrust_traj.shape[1] if thrust_traj.ndim > 1 else 1
        gimbal_traj = np.zeros((3, N_nodes))
        for k in range(N_nodes):
            T_vec = thrust_traj[:, k] if thrust_traj.ndim > 1 else thrust_traj
            T_mag = np.linalg.norm(T_vec)
            if T_mag > 1e-3:
                thrust_dir_I = T_vec / T_mag
                q = quat_traj[:, k] if quat_traj.ndim > 1 else quat_traj
                from rlv_gnc.core.quaternion import quat_to_dcm
                C_IB = quat_to_dcm(q)
                thrust_dir_B = C_IB.T @ thrust_dir_I
                gimbal_traj[0, k] = 0.0
                gimbal_traj[1, k] = np.arcsin(np.clip(-thrust_dir_B[2], -1, 1))
                gimbal_traj[2, k] = np.arcsin(np.clip(thrust_dir_B[1], -1, 1))

        pos_nl = np.array(positions)
        vel_nl = np.array(velocities)

        # 3D Trajectory
        ax = axes[0, 0]
        ax.plot(pos_traj[1, :], pos_traj[0, :], 'b-', label='SCvX')
        ax.plot(pos_nl[:, 1], pos_nl[:, 0], 'r--', label='Nonlinear')
        ax.plot([0], [0], 'k*', markersize=15)
        ax.set_xlabel('Downrange [m]')
        ax.set_ylabel('Altitude [m]')
        ax.set_title('Trajectory (Alt vs Downrange)')
        ax.axis('equal')
        ax.legend()
        ax.grid(True)

        # Altitude
        ax = axes[0, 1]
        ax.plot(t_traj, pos_traj[0, :], 'b-', label='SCvX')
        if len(pos_nl) > 0:
            t_nl = np.arange(len(pos_nl)) * dt_plant
            ax.plot(t_nl, pos_nl[:, 0], 'r--', label='Nonlinear')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Altitude [m]')
        ax.set_title('Altitude vs Time')
        ax.legend()
        ax.grid(True)

        # Velocity
        ax = axes[0, 2]
        speed_scvx = np.linalg.norm(vel_traj, axis=0)
        ax.plot(t_traj, speed_scvx, 'b-', label='SCvX')
        if len(vel_nl) > 0:
            ax.plot(t_nl, np.linalg.norm(vel_nl, axis=1), 'r--', label='Nonlinear')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Speed [m/s]')
        ax.set_title('Speed vs Time')
        ax.legend()
        ax.grid(True)

        # Thrust - thrust is at N nodes (intervals), time_nodes at N+1 points
        ax = axes[1, 0]
        thrust_mag_traj = np.linalg.norm(thrust_traj, axis=0) if thrust_traj.ndim > 1 else thrust_traj
        # Time for thrust: mid-points of intervals
        if len(thrust_mag_traj) == len(t_traj) - 1:
            t_thrust = (t_traj[:-1] + t_traj[1:]) / 2
        else:
            t_thrust = t_traj[:len(thrust_mag_traj)]
        ax.plot(t_thrust, thrust_mag_traj, 'g-')
        ax.axhline(vehicle.thrust_max, color='r', linestyle=':', label='T_max')
        ax.axhline(vehicle.thrust_min, color='r', linestyle=':', label='T_min')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Thrust [N]')
        ax.set_title('Thrust Profile')
        ax.legend()
        ax.grid(True)

        # Gimbal - gimbal is at N nodes (intervals)
        ax = axes[1, 1]
        for i, label in enumerate(['Pitch', 'Yaw', 'Roll']):
            if len(gimbal_traj[i, :]) == len(t_traj) - 1:
                ax.plot(t_thrust, np.degrees(gimbal_traj[i, :]), label=label)
            else:
                ax.plot(t_traj[:len(gimbal_traj[i, :])], np.degrees(gimbal_traj[i, :]), label=label)
        gimbal_limit = np.radians(getattr(vehicle, 'gimbal_max_deg', 15.0))
        ax.axhline(np.degrees(gimbal_limit), color='r', linestyle=':', label='Limit')
        ax.axhline(-np.degrees(gimbal_limit), color='r', linestyle=':')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Gimbal [deg]')
        ax.set_title('Gimbal Angles')
        ax.legend()
        ax.grid(True)

        # Omega
        ax = axes[1, 2]
        for i, label in enumerate(['Roll', 'Pitch', 'Yaw']):
            ax.plot(t_traj, np.degrees(omega_traj[i, :]), label=label)
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Omega [deg/s]')
        ax.set_title('Body Rates')
        ax.legend()
        ax.grid(True)

        # Mass
        ax = axes[2, 0]
        ax.plot(t_traj, mass_traj, 'm-')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Mass [kg]')
        ax.set_title('Mass vs Time')
        ax.grid(True)

        # Tilt angle
        ax = axes[2, 1]
        tilt = []
        for i in range(len(t_traj)):
            q = quat_traj[:, i]
            from rlv_gnc.core.quaternion import quat_to_dcm
            C_IB = quat_to_dcm(q)
            x_body_I = C_IB[:, 0]
            cos_tilt = np.clip(x_body_I[0], -1, 1)
            tilt.append(np.degrees(np.arccos(cos_tilt)))
        ax.plot(t_traj, tilt, 'b-')
        ax.axhline(scvx_cfg.max_tilt_deg, color='r', linestyle=':', label='Limit')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Tilt [deg]')
        ax.set_title('Tilt from Vertical')
        ax.legend()
        ax.grid(True)

        # Position error (nonlinear vs SCvX)
        ax = axes[2, 2]
        if len(pos_nl) > 0:
            min_len = min(len(pos_traj[0, :]), len(pos_nl))
            pos_err = np.linalg.norm(pos_nl[:min_len] - pos_traj[:, :min_len].T, axis=1)
            ax.plot(t_nl[:min_len], pos_err, 'r-')
            ax.set_xlabel('Time [s]')
            ax.set_ylabel('Position Error [m]')
            ax.set_title('Nonlinear vs SCvX Position Error')
            ax.grid(True)

        plt.tight_layout()
        save_plot(fig, "step_09_scvx_6dof.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - SCvX solved, small virtual control, good nonlinear match")
        return 0
    else:
        print("  OVERALL: FAIL - SCvX issues (see iteration table and errors above)")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())