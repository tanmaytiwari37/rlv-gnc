#!/usr/bin/env python
"""
STEP 12: Full Closed-Loop GNC Simulation
=========================================

What we are checking: The complete GNC loop (dynamics → MEKF → TV-LQR → SCvx replanner)
at all rates (plant 500 Hz, nav 100 Hz, control 50 Hz, guidance 0.5 Hz). Log at every
guidance call: solver status, what reference controller tracks (new/previous/none),
commanded vs actual thrust. Print touchdown metrics and save plots.

Why it matters for landing a rocket: This is the end-to-end test. All previous steps
passing but this failing means integration bugs (timing, data flow, frame mismatches).

Key equations:
- Multi-rate scheduler: plant 500Hz, nav 100Hz, control 50Hz, guidance 0.5Hz
- Guidance replans at 0.5Hz using MEKF state estimate
- Controller tracks latest trajectory at 50Hz
- Plant integrates at 500Hz with actuator dynamics
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, LOGS
)

# Project imports
from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.scheduler import (
    MultiRateScheduler, SchedulerConfig, run_closed_loop_simulation
)


def main() -> int:
    print_banner(
        12, "Full Closed-Loop GNC Simulation",
        "Complete GNC loop at all rates. Log guidance events, reference tracking, "
        "commanded vs actual thrust. End-to-end integration test.",
        "Integration bugs (timing, data flow, frames) only appear in full loop",
        "Scheduler: plant 500Hz, nav 100Hz, control 50Hz, guidance 0.5Hz"
    )

    all_passed = True

    # --- 1. Run full closed-loop simulation ---
    print("\n  1. Running full closed-loop simulation...")
    print("     Rates: Plant=500Hz, Nav=100Hz, Control=50Hz, Guidance=0.5Hz")

    log = run_closed_loop_simulation(
        config_path="configs/vehicle.yaml",
        seed=42
    )

    print(f"    Simulation complete: {log.step} steps, {log.time[-1]:.2f}s")
    print(f"    Final altitude: {log.true_state[-1, 0]:.2f} m")
    print(f"    Final velocity: {log.true_state[-1, 3:6]} m/s")

    # --- 2. Guidance replan log ---
    print("\n  2. Guidance Replan Events:")
    if hasattr(log, 'replan_times') and len(log.replan_times) > 0:
        for i, (t, success) in enumerate(zip(log.replan_times, log.replan_success)):
            status = "SUCCESS" if success else "FAILED"
            print(f"    Replan {i+1}: t={t:.1f}s, {status}")
    else:
        print("    No replan events logged (check scheduler)")

    # --- 3. Touchdown metrics ---
    print("\n  3. Touchdown Metrics:")
    final_pos = log.true_state[-1]
    final_vel = log.true_state[-1, 3:6]

    speed = np.linalg.norm(final_vel)
    downrange = np.sqrt(final_pos[1]**2 + final_pos[2]**2)

    # Tilt
    from rlv_gnc.core.quaternion import quat_to_dcm
    q = log.true_state[-1, 6:10]
    C_IB = quat_to_dcm(q)
    x_body_I = C_IB[:, 0]
    tilt = np.degrees(np.arccos(np.clip(x_body_I[0], -1, 1)))

    print(f"    Position: {final_pos} m")
    print(f"    Velocity: {final_vel} m/s")
    print(f"    Speed: {speed:.2f} m/s")
    print(f"    Downrange error: {downrange:.2f} m")
    print(f"    Tilt: {tilt:.2f} deg")

    # Success criteria
    print_result("Landed (altitude ~ 0)", final_pos[0], 0.0, tol=2.0, unit="m")
    print_result("Speed < 5 m/s", speed, 0.0, tol=5.0, unit="m/s")
    print_result("Downrange < 10 m", downrange, 0.0, tol=10.0, unit="m")
    print_result("Tilt < 5 deg", tilt, 0.0, tol=5.0, unit="deg")

    if speed > 5.0 or downrange > 10.0 or tilt > 5.0:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/simulation/scheduler.py: Multi-rate timing bug",
            "rlv_gnc/guidance/replanner.py: SCvx fails in closed loop",
            "rlv_gnc/control/tv_lqr.py: Controller can't track replanned trajectory",
            "rlv_gnc/navigation/mekf.py: MEKF estimate diverges",
            "Config: Initial conditions infeasible for guidance"
        ])

    # --- 4. Control tracking: commanded vs actual ---
    print("\n  4. Thrust Command vs Actual:")
    thrust_cmd = log.thrust_cmd
    thrust_act = log.thrust_actual
    thrust_diff = np.abs(thrust_cmd * cfg["vehicle"]["thrust_max"] - thrust_act)
    print(f"    Max thrust difference: {np.max(thrust_diff):.1f} N")
    print(f"    RMS thrust difference: {np.sqrt(np.mean(thrust_diff**2)):.1f} N")

    # --- 5. Navigation vs True state ---
    print("\n  5. Navigation vs True State (final):")
    nav_pos = log.nav_state[-1, 0:3]
    nav_vel = log.nav_state[-1, 3:6]
    true_pos = log.true_state[-1, 0:3]
    true_vel = log.true_state[-1, 3:6]

    pos_err = np.linalg.norm(nav_pos - true_pos)
    vel_err = np.linalg.norm(nav_vel - true_vel)
    print(f"    Position error: {pos_err:.2f} m")
    print(f"    Velocity error: {vel_err:.2f} m/s")

    print_result("Nav position error < 5m", pos_err, 0.0, tol=5.0, unit="m")
    print_result("Nav velocity error < 1m/s", vel_err, 0.0, tol=1.0, unit="m/s")

    # --- 6. Reference trajectory tracking ---
    print("\n  6. Reference Tracking (position/velocity):")
    if hasattr(log, 'ref_position') and log.ref_position.size > 0:
        ref_pos = log.ref_position
        ref_vel = log.ref_velocity

        # Match time indices (ref logged at 50Hz, true at 500Hz)
        # Use logged times
        true_t = log.time
        # For simplicity, compare final
        final_ref_pos = ref_pos[-1]
        final_ref_vel = ref_vel[-1]

        track_pos_err = np.linalg.norm(true_pos - final_ref_pos)
        track_vel_err = np.linalg.norm(true_vel - final_ref_vel)
        print(f"    Position tracking error: {track_pos_err:.2f} m")
        print(f"    Velocity tracking error: {track_vel_err:.2f} m/s")

    # --- 7. Save comprehensive plots ---
    print("\n  7. Saving full closed-loop plots...")
    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    fig.suptitle("Full Closed-Loop GNC Simulation")

    t = log.time
    true_state = log.true_state
    nav_state = log.nav_state

    # Altitude
    ax = axes[0, 0]
    ax.plot(t, true_state[:, 0], 'b-', label='True')
    ax.plot(t, nav_state[:, 0], 'r--', label='Nav', alpha=0.7)
    if hasattr(log, 'ref_position') and log.ref_position.size > 0:
        ax.plot(t, log.ref_position[:, 0], 'g:', label='Ref')
    ax.set_ylabel('Altitude [m]')
    ax.set_title('Altitude')
    ax.legend()
    ax.grid(True)

    # Downrange
    ax = axes[0, 1]
    dr_true = np.sqrt(true_state[:, 1]**2 + true_state[:, 2]**2)
    dr_nav = np.sqrt(nav_state[:, 1]**2 + nav_state[:, 2]**2)
    ax.plot(t, dr_true, 'b-', label='True')
    ax.plot(t, dr_nav, 'r--', label='Nav', alpha=0.7)
    if hasattr(log, 'ref_position') and log.ref_position.size > 0:
        dr_ref = np.sqrt(log.ref_position[:, 1]**2 + log.ref_position[:, 2]**2)
        ax.plot(t, dr_ref, 'g:', label='Ref')
    ax.set_ylabel('Downrange [m]')
    ax.set_title('Downrange')
    ax.legend()
    ax.grid(True)

    # Velocity
    ax = axes[0, 2]
    for i, label in enumerate(['Up', 'East', 'North']):
        ax.plot(t, true_state[:, 3+i], 'b-', alpha=0.5)
        ax.plot(t, nav_state[:, 3+i], 'r--', alpha=0.5)
    ax.set_ylabel('Velocity [m/s]')
    ax.set_title('Velocity Components')
    ax.grid(True)

    # 3D Trajectory
    ax = axes[1, 0]
    ax.plot(true_state[:, 1], true_state[:, 0], 'b-', label='True')
    ax.plot(nav_state[:, 1], nav_state[:, 0], 'r--', label='Nav', alpha=0.7)
    ax.plot([0], [0], 'k*', markersize=15, label='Target')
    ax.set_xlabel('Downrange [m]')
    ax.set_ylabel('Altitude [m]')
    ax.set_title('Trajectory (Vertical Plane)')
    ax.axis('equal')
    ax.legend()
    ax.grid(True)

    # Tilt
    ax = axes[1, 1]
    tilt_hist = []
    for q in true_state[:, 6:10]:
        C = quat_to_dcm(q)
        tilt_hist.append(np.degrees(np.arccos(np.clip(C[0, 0], -1, 1))))
    ax.plot(t, tilt_hist, 'b-')
    ax.axhline(5, color='r', linestyle=':', label='5 deg target')
    ax.set_ylabel('Tilt [deg]')
    ax.set_title('Tilt from Vertical')
    ax.legend()
    ax.grid(True)

    # Thrust
    ax = axes[1, 2]
    ax.plot(t, thrust_cmd * cfg["vehicle"]["thrust_max"] / 1000, 'b-', label='Cmd [kN]')
    ax.plot(t, thrust_act / 1000, 'r--', label='Actual [kN]')
    if hasattr(log, 'ref_thrust') and log.ref_thrust.size > 0:
        ax.plot(t, log.ref_thrust / 1000, 'g:', label='Ref [kN]')
    ax.set_ylabel('Thrust [kN]')
    ax.set_title('Thrust Command vs Actual')
    ax.legend()
    ax.grid(True)

    # Gimbal
    ax = axes[2, 0]
    for i, label in enumerate(['Pitch', 'Yaw', 'Roll']):
        ax.plot(t, np.degrees(log.gimbal_cmd[:, i]), label=f'Cmd {label}')
        ax.plot(t, np.degrees(log.gimbal_actual[:, i]), '--', label=f'Act {label}')
    ax.set_ylabel('Gimbal [deg]')
    ax.set_title('Gimbal Commands')
    ax.legend(ncol=2)
    ax.grid(True)

    # Position error (Nav - True)
    ax = axes[2, 1]
    pos_err = nav_state[:, 0:3] - true_state[:, 0:3]
    for i, label in enumerate(['Up', 'East', 'North']):
        ax.plot(t, pos_err[:, i], label=label)
    ax.axhline(0, color='k', linestyle='--')
    ax.set_ylabel('Position Error [m]')
    ax.set_title('Navigation - True Position Error')
    ax.legend()
    ax.grid(True)

    # Velocity error
    ax = axes[2, 2]
    vel_err = nav_state[:, 3:6] - true_state[:, 3:6]
    for i, label in enumerate(['Up', 'East', 'North']):
        ax.plot(t, vel_err[:, i], label=label)
    ax.axhline(0, color='k', linestyle='--')
    ax.set_ylabel('Velocity Error [m/s]')
    ax.set_title('Navigation - True Velocity Error')
    ax.legend()
    ax.grid(True)

    # Mass
    ax = axes[3, 0]
    ax.plot(t, true_state[:, 6] if true_state.shape[1] > 6 else [], 'm-')  # Mass not in 13-state
    ax.set_ylabel('Mass [kg]')
    ax.set_title('Mass (not in 13-state, check log)')
    ax.grid(True)

    # Replan events
    ax = axes[3, 1]
    if hasattr(log, 'replan_times') and len(log.replan_times) > 0:
        replan_t = np.array(log.replan_times)
        replan_s = np.array(log.replan_success, dtype=int)
        ax.plot(replan_t, replan_s, 'bo-', markersize=8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['FAIL', 'SUCCESS'])
        ax.set_ylabel('Replan Success')
        ax.set_title('Guidance Replan Events')
    else:
        ax.text(0.5, 0.5, 'No replan data', ha='center', va='center')
        ax.set_title('Guidance Replan Events')
    ax.grid(True)

    # Speed
    ax = axes[3, 2]
    speed_true = np.linalg.norm(true_state[:, 3:6], axis=1)
    speed_nav = np.linalg.norm(nav_state[:, 3:6], axis=1)
    ax.plot(t, speed_true, 'b-', label='True')
    ax.plot(t, speed_nav, 'r--', label='Nav')
    ax.set_ylabel('Speed [m/s]')
    ax.set_title('Speed')
    ax.legend()
    ax.grid(True)

    for ax in axes.flat:
        ax.set_xlabel('Time [s]')

    plt.tight_layout()
    save_plot(fig, "step_12_closed_loop.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Full GNC loop works, successful landing")
        return 0
    else:
        print("  OVERALL: FAIL - Full loop issues (see metrics above)")
        return 1


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())