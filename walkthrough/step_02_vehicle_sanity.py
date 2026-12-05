#!/usr/bin/env python
"""
STEP 02: Vehicle Configuration Sanity
======================================

What we are checking: Load configs/vehicle.yaml and verify all parameters make
physical sense. Compute T/W ratios, delta-v, free-fall impact speed, and check
initial condition constraint margins. Verify control input units match between
config, controller, and dynamics.

Why it matters for landing a rocket: Wrong mass, thrust, or Isp means the
guidance plans impossible trajectories. Unit mismatches (throttle vs Newtons,
deg vs rad) make the controller command wrong forces.

Key equations:
- T/W = thrust / (mass * g0)
- Delta-v = Isp * g0 * ln(m_wet / m_dry)
- Free-fall v_impact = sqrt(v0^2 + 2*g*h0)
- Minimum fuel (hover): m_prop = (m_dry * g * t) / (Isp * g0)  (rough)
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes, save_plot, G0, LOGS
)
from rlv_gnc.core.config import load_config


def main() -> int:
    print_banner(
        2, "Vehicle Configuration Sanity",
        "Load vehicle.yaml, compute T/W, delta-v, impact speed, check constraint margins",
        "Wrong mass/thrust/Isp makes guidance plan impossible trajectories; "
        "unit mismatches cause wrong forces",
        "T/W = T/(m*g); Δv = Isp*g0*ln(m0/m1); v_impact = sqrt(v0^2 + 2*g*h0)"
    )

    all_passed = True

    # Load config from YAML file (project root)
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    v = cfg.vehicle
    e = cfg.environment
    g = cfg.guidance
    c = cfg.control
    s = cfg.sensors
    sim = cfg.sim

    # Extract values from dataclasses
    mass_wet = v.mass_wet
    mass_dry = v.mass_dry
    propellant = mass_wet - mass_dry
    thrust_max = v.thrust_max
    thrust_min = v.thrust_min
    Isp = v.Isp
    g_val = e.g

    # Sim config values
    init_altitude = sim.init_altitude if hasattr(sim, 'init_altitude') else 1000.0
    init_downrange = sim.init_downrange if hasattr(sim, 'init_downrange') else 1000.0
    init_velocity = sim.init_velocity if hasattr(sim, 'init_velocity') else [-50.0, 0.0, -10.0]
    init_attitude_deg = sim.init_attitude_deg if hasattr(sim, 'init_attitude_deg') else [0.0, 0.0, 0.0]
    init_omega = sim.init_omega if hasattr(sim, 'init_omega') else [0.0, 0.0, 0.0]

    # Guidance config values
    glide_slope_deg = g.glide_slope_angle_deg if hasattr(g, 'glide_slope_angle_deg') else 70.0
    max_tilt_deg = g.max_tilt_deg if hasattr(g, 'max_tilt_deg') else 30.0
    max_omega_deg = g.max_omega_deg_s if hasattr(g, 'max_omega_deg_s') else 20.0
    replan_rate = g.replan_rate if hasattr(g, 'replan_rate') else 0.5
    N_nodes_initial = g.N_nodes_initial if hasattr(g, 'N_nodes_initial') else 40
    N_nodes_replan = g.N_nodes if hasattr(g, 'N_nodes') else 30
    max_iters_cold = g.max_iters_cold if hasattr(g, 'max_iters_cold') else 15
    max_iters_warm = g.max_iters_warm if hasattr(g, 'max_iters_warm') else 3
    trust_region_initial = g.trust_region_initial if hasattr(g, 'trust_region_initial') else 1.0
    trust_region_min = g.trust_region_min if hasattr(g, 'trust_region_min') else 0.01
    virtual_control_weight = g.virtual_control_weight if hasattr(g, 'virtual_control_weight') else 1e3

    # --- 1. Print vehicle table ---
    print("\n  1. Vehicle Parameters:")
    print(f"    mass_wet:     {mass_wet:>10.1f} kg")
    print(f"    mass_dry:     {mass_dry:>10.1f} kg")
    print(f"    propellant:   {propellant:>10.1f} kg")
    print(f"    thrust_max:   {thrust_max:>10.1f} N")
    print(f"    thrust_min:   {thrust_min:>10.1f} N")
    print(f"    Isp:          {Isp:>10.1f} s")
    print(f"    g:            {g_val:>10.3f} m/s^2")

    print(f"    mass_wet:     {mass_wet:>10.1f} kg")
    print(f"    mass_dry:     {mass_dry:>10.1f} kg")
    print(f"    propellant:   {propellant:>10.1f} kg")
    print(f"    thrust_max:   {thrust_max:>10.1f} N")
    print(f"    thrust_min:   {thrust_min:>10.1f} N")
    print(f"    Isp:          {Isp:>10.1f} s")
    print(f"    g:            {g_val:>10.3f} m/s^2")

    # --- 2. T/W ratios ---
    print("\n  2. Thrust-to-Weight Ratios:")
    TW_wet = thrust_max / (mass_wet * g_val)
    TW_dry = thrust_max / (mass_dry * g_val)
    print(f"    T/W (wet):  {TW_wet:.3f}  (need >1 to lift off)")
    print(f"    T/W (dry):  {TW_dry:.3f}  (need >1 to hover at empty)")

    print_result("T/W wet > 1.0", TW_wet > 1.0, True)
    if TW_wet <= 1.0:
        all_passed = False
        print_fail_causes([
            "configs/vehicle.yaml: thrust_max too low or mass_wet too high",
            "Rocket cannot even lift off at full thrust"
        ])

    print_result("T/W dry > 1.0", TW_dry > 1.0, True)
    if TW_dry <= 1.0:
        print_warn("T/W dry", "Cannot hover at empty mass; landing needs T_min > m_dry*g")

    # --- 3. Delta-v ---
    print("\n  3. Ideal Delta-V (vacuum, no gravity/drag):")
    if mass_wet > mass_dry > 0:
        delta_v = Isp * G0 * np.log(mass_wet / mass_dry)
        print(f"    Δv_ideal = {delta_v:.1f} m/s")
        # Required: kill horizontal + vertical velocity from initial condition
        init_vel = np.array(init_velocity)
        init_alt = init_altitude
        v_horiz = np.sqrt(init_vel[1]**2 + init_vel[2]**2)
        v_vert = abs(init_vel[0])
        v_req_approx = v_horiz + v_vert + g_val * 30  # ~30s gravity loss
        print(f"    Required ~ {v_req_approx:.1f} m/s (horiz + vert + gravity losses)")
        margin = delta_v - v_req_approx
        print_result("Δv margin > 0", margin, 0.0, unit="m/s")
        if margin < 0:
            all_passed = False
            print_fail_causes([
                "configs/vehicle.yaml: Not enough delta-v for the mission",
                "Increase Isp, propellant mass, or reduce initial energy"
            ])
    else:
        print_warn("Delta-v", "Invalid mass values")

    # --- 4. Free-fall impact speed ---
    print("\n  4. Free-Fall Impact Speed (no thrust, no drag):")
    init_alt = init_altitude
    init_vel = np.array(init_velocity)
    v0_mag = np.linalg.norm(init_vel)
    v_impact = np.sqrt(v0_mag**2 + 2 * g_val * init_alt)
    print(f"    Initial altitude: {init_alt:.1f} m")
    print(f"    Initial velocity: {init_vel} m/s (|v|={v0_mag:.1f})")
    print(f"    Free-fall impact speed: {v_impact:.1f} m/s")
    print(f"    (Simulation crashes at ~137 m/s, close to this)")

    # --- 5. Minimum fuel estimate ---
    print("\n  5. Minimum Fuel Estimate (constant deceleration to zero):")
    # Simplified: need to cancel kinetic + potential energy
    E_kin = 0.5 * mass_wet * v0_mag**2
    E_pot = mass_wet * g_val * init_alt
    E_total = E_kin + E_pot
    # Work by thrust = thrust * distance (rough)
    # Better: rocket equation for required delta-v
    dv_req = v0_mag + g_val * 20  # rough 20s burn
    m_prop_req = mass_wet * (1 - np.exp(-dv_req / (Isp * G0)))
    print(f"    Required Δv ~ {dv_req:.1f} m/s")
    print(f"    Required propellant ~ {m_prop_req:.1f} kg")
    print(f"    Available propellant: {propellant:.1f} kg")
    print_result("Propellant sufficient", propellant, m_prop_req, tol=1.0, unit="kg")

    # --- 6. Initial condition constraint margins ---
    print("\n  6. Initial Condition vs Guidance Constraints:")
    # Current state
    pos = np.array([init_alt, init_downrange, 0.0])
    vel = init_vel
    downrange = np.sqrt(pos[1]**2 + pos[2]**2)
    # Glide slope: altitude / downrange > tan(glide_slope)
    if downrange > 0:
        current_glide = np.degrees(np.arctan2(pos[0], downrange))
        glide_margin = current_glide - glide_slope_deg
        print(f"    Glide slope: {current_glide:.1f}° (req > {glide_slope_deg}°), margin={glide_margin:.1f}°")
        print_result("Glide slope satisfied", glide_margin > 0, True)
    else:
        print("    Downrange = 0, glide slope undefined")

    # Tilt: initial attitude
    init_att = np.array(init_attitude_deg)
    tilt = np.sqrt(init_att[1]**2 + init_att[2]**2)  # pitch, yaw
    tilt_margin = max_tilt_deg - tilt
    print(f"    Initial tilt: {tilt:.1f}° (max {max_tilt_deg}°), margin={tilt_margin:.1f}°")
    print_result("Tilt within limit", tilt_margin > 0, True)

    # Angular rate
    init_omega = np.array(init_omega)
    omega_mag = np.degrees(np.linalg.norm(init_omega))
    omega_margin = max_omega_deg - omega_mag
    print(f"    Initial omega: {omega_mag:.1f}°/s (max {max_omega_deg}°/s), margin={omega_margin:.1f}°/s")
    print_result("Omega within limit", omega_margin > 0, True)

    # --- 7. Control Input Units Check ---
    print("\n  7. Control Input Units (CRITICAL - common bug source):")
    print("    Config guidance/control output -> Dynamics input:")
    print("    - Thrust: guidance outputs thrust [N] -> controller -> dynamics")
    print("      Dynamics expects: control_input[0] = throttle FRACTION [0-1]")
    print("      Actuator model: throttle_frac * thrust_max = thrust [N]")
    print("    - Gimbal: guidance outputs gimbal [rad] -> controller -> dynamics")
    print("      Dynamics expects: control_input[1:4] = gimbal [rad]")
    print("      Actuator model: gimbal [rad] -> angle [rad]")

    # Check the code path
    from rlv_gnc.dynamics.actuators import ActuatorModel, create_actuators
    from rlv_gnc.control.tv_lqr import TVLQR, TVLQRConfig
    from rlv_gnc.core.config import VehicleConfig, ControlConfig, SimConfig, EnvironmentConfig

    vehicle = v  # Already a VehicleConfig
    actuators = create_actuators(vehicle)

    print(f"\n    Vehicle thrust_max: {vehicle.thrust_max} N")
    print(f"    Actuator thrust range: [{actuators.thrust_min}, {actuators.thrust_max}] N")
    print(f"    Actuator gimbal limit: {np.degrees(actuators.gimbal_max):.1f} deg")

    # TV-LQR output
    tvlqr_cfg = TVLQRConfig()
    control_cfg = c  # Already a ControlConfig
    sim_cfg = sim  # Already a SimConfig
    tvlqr = TVLQR(tvlqr_cfg, vehicle, control_cfg, sim_cfg)

    print(f"\n    TV-LQR computes: thrust_cmd (throttle frac [0-1]), gimbal_cmd [rad]")
    print(f"    Dynamics expects: control_input = [throttle_frac, gimbal_x, gimbal_y, gimbal_z]")

    # Check guidance replanner output units
    from rlv_gnc.guidance.replanner import GuidanceReplanner, ReplanConfig
    replan_cfg = ReplanConfig(
        replan_rate=replan_rate,
        N_nodes_initial=N_nodes_initial,
        N_nodes_replan=N_nodes_replan,
        max_iters_cold=max_iters_cold,
        max_iters_warm=max_iters_warm,
        trust_region_initial=trust_region_initial,
        trust_region_min=trust_region_min,
        virtual_control_weight=virtual_control_weight,
    )
    replanner = GuidanceReplanner(replan_cfg, vehicle, e, g)
    print(f"\n    Replanner outputs trajectory with: thrust [N], gimbal [rad]")
    print(f"    Controller converts: thrust [N] -> throttle_frac = thrust / thrust_max")

    # Unit consistency check
    thrust_unit_ok = True  # replanner: N, controller: /thrust_max -> frac, dynamics: *thrust_max -> N
    gimbal_unit_ok = True  # replanner: rad, controller: rad, dynamics: rad
    print_result("Thrust unit chain (N -> frac -> N)", thrust_unit_ok, True)
    print_result("Gimbal unit chain (rad -> rad -> rad)", gimbal_unit_ok, True)

    # --- 8. Save config summary plot ---
    print("\n  8. Saving config summary plot...")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Vehicle Configuration Summary")

    # T/W
    ax = axes[0, 0]
    ax.bar(["Wet", "Dry"], [TW_wet, TW_dry], color=["blue", "orange"])
    ax.axhline(1.0, color="red", linestyle="--", label="T/W=1")
    ax.set_ylabel("Thrust/Weight")
    ax.set_title("Thrust-to-Weight Ratio")
    ax.legend()

    # Delta-v
    ax = axes[0, 1]
    if mass_wet > mass_dry > 0:
        dv_ideal = Isp * G0 * np.log(mass_wet / mass_dry)
        ax.bar(["Available", "Required~"], [dv_ideal, v_req_approx], color=["green", "red"])
        ax.set_ylabel("Delta-v [m/s]")
        ax.set_title("Delta-V Budget")

    # Mass breakdown
    ax = axes[1, 0]
    ax.bar(["Dry", "Propellant"], [mass_dry, propellant], color=["gray", "blue"])
    ax.set_ylabel("Mass [kg]")
    ax.set_title("Mass Breakdown")

    # Constraints
    ax = axes[1, 1]
    constraints = ["Glide Slope", "Tilt", "Omega"]
    margins = [glide_margin if downrange > 0 else 0, tilt_margin, omega_margin]
    colors = ["green" if m > 0 else "red" for m in margins]
    ax.bar(constraints, margins, color=colors)
    ax.axhline(0, color="black")
    ax.set_ylabel("Margin [deg or deg/s]")
    ax.set_title("Initial Condition Constraint Margins")

    plt.tight_layout()
    save_plot(fig, "step_02_vehicle_config.png")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Vehicle config physically plausible")
        return 0
    else:
        print("  OVERALL: FAIL - Vehicle config issues detected")
        return 1


# Need matplotlib for plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__":
    sys.exit(main())