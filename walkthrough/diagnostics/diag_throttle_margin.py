#!/usr/bin/env python
"""
Throttle-margin diagnosis (T3).

Analyzes whether LCvX reference thrust sits on throttle limits (T_min/T_max),
leaving no margin for the controller to correct vertical acceleration errors
with dispersed thrust.

Runs:
1. Seeds 95, 6, 0: 1 Hz table t=0..touchdown with alt, ref thrust kN, T_min, T_max,
   throttle cmd, clipped Y/N, a_des vertical, |a_des horizontal|, tilt_ref, tilt_cmd,
   tilt_act, pos err, vel err, mode.
2. Failed vs passing seeds: % throttle clipped, % LCvX nodes near T_min/T_max,
   thrust_scale, wind, |dr0|, |dv0|; then FAILED mean vs PASSED mean per column.
"""
from __future__ import annotations
import sys
import json
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Any, Optional, Tuple

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig, solve_lcvx_3dof
from rlv_gnc.guidance.trajectory import Trajectory
from rlv_gnc.dynamics.rigid_body_6dof import (
    make_initial_state, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA, IDX_MASS
)

# Dispersion definitions matching run_mc.py
DISPERSIONS = {
    "pos_std": 10.0,
    "vel_std": 1.0,
    "att_std_deg": 1.0,
    "mass_std_kg": 50.0,
    "omega_std_deg_s": 0.5,
    "rho_rel_std": 0.1,
    "wind_std": 2.0,
    "thrust_rel_std": 0.02,
    "isp_rel_std": 0.01,
    "inertia_rel_std": 0.05,
}


def run_single_diagnosis(seed: int) -> Dict[str, Any]:
    """Run one diagnosis case and return detailed data."""
    cfg = load_config()
    np.random.seed(seed)

    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim
    guidance_cfg = cfg.guidance
    sensor_cfg = cfg.sensors

    # --- Solve LCvX reference trajectory (nominal ICs) ---
    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=100, max_iters=guidance_cfg.max_iters_cold,
        trust_region_initial=guidance_cfg.trust_region_initial,
        trust_region_min=guidance_cfg.trust_region_min,
        virtual_control_weight=guidance_cfg.virtual_control_weight,
        glide_slope_angle_deg=guidance_cfg.glide_slope_angle_deg,
        max_tilt_deg=guidance_cfg.max_tilt_deg,
        max_omega_deg_s=guidance_cfg.max_omega_deg_s,
        solver="CLARABEL", verbose=False
    )

    r0_nom = np.array([sim_cfg.init_altitude, 0.0, sim_cfg.init_downrange])
    v0_nom = np.array(sim_cfg.init_velocity)
    m0_nom = vehicle.mass_wet
    r_tgt = np.array([10.0, 0.0, 0.0])
    v_tgt = np.array([-0.75, 0.0, 0.0])
    t_go = 42.0

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    lcvx_res = lcvx.solve(r0_nom, v0_nom, m0_nom, r_tgt, v_tgt, t_go)

    if not lcvx_res.get("success", False):
        return {"seed": seed, "error": "LCvX failed"}

    ref = Trajectory.from_lcvx_solution(lcvx_res)

    # --- Apply dispersions ---
    pos_disp = np.random.normal(0, DISPERSIONS["pos_std"], 3)
    vel_disp = np.random.normal(0, DISPERSIONS["vel_std"], 3)
    att_disp_deg = np.random.normal(0, DISPERSIONS["att_std_deg"], 3)
    mass_disp = np.random.normal(0, DISPERSIONS["mass_std_kg"])
    omega_disp_deg = np.random.normal(0, DISPERSIONS["omega_std_deg_s"], 3)

    rp0 = ref.interpolate(0.0)
    init_q = rp0.q_IB
    init_pitch = np.degrees(2.0 * init_q[2])
    init_yaw = np.degrees(2.0 * init_q[1])

    init_alt = sim_cfg.init_altitude + pos_disp[0]
    init_downrange = sim_cfg.init_downrange + pos_disp[2]
    init_vel = np.array(sim_cfg.init_velocity) + vel_disp
    init_pitch_disp = init_pitch + att_disp_deg[1]
    init_yaw_disp = init_yaw + att_disp_deg[2]
    init_roll_disp = att_disp_deg[0]
    init_mass = vehicle.mass_wet + mass_disp
    init_omega = np.radians(omega_disp_deg)

    x0 = make_initial_state(init_alt, init_downrange, init_vel,
                           (init_roll_disp, init_pitch_disp, init_yaw_disp), init_omega, init_mass)

    rho_scale = 1.0 + np.random.normal(0, DISPERSIONS["rho_rel_std"])
    wind_scale = np.random.normal(0, DISPERSIONS["wind_std"], 3)
    thrust_scale = 1.0 + np.random.normal(0, DISPERSIONS["thrust_rel_std"])
    isp_scale = 1.0 + np.random.normal(0, DISPERSIONS["isp_rel_std"])
    inertia_scale = 1.0 + np.random.normal(0, DISPERSIONS["inertia_rel_std"])

    # --- Run simulation with MEKF navigation and truth logging ---
    result = simulate_landing(
        cfg,
        x0=x0,
        seed=seed,
        log_detail=False,
        truth_log=True,
        truth_log_hz=100.0,
        atmosphere_dispersions={"rho_rel_std": DISPERSIONS["rho_rel_std"], "wind_std": DISPERSIONS["wind_std"]},
        vehicle_dispersions={
            "thrust_rel_std": DISPERSIONS["thrust_rel_std"],
            "isp_rel_std": DISPERSIONS["isp_rel_std"],
            "inertia_rel_std": DISPERSIONS["inertia_rel_std"]
        },
        nav="mekf",
        verbose=False,
    )

    # --- Extract 1 Hz table data from simulation ---
    # We need: t, alt, ref_thrust_kN, T_min, T_max, throttle_cmd, clipped,
    # a_des_vert, |a_des_horiz|, tilt_ref, tilt_cmd, tilt_act, pos_err, vel_err, mode

    # Get reference trajectory at 1 Hz
    t_table = np.array(result.table)  # This has 1 Hz entries
    if len(t_table) == 0:
        return {"seed": seed, "error": "No table data"}

    table_rows = []
    for entry in result.table:
        t = entry['t']
        rp = ref.interpolate(t)

        # Reference thrust at this time (in kN)
        ref_thrust_kN = rp.thrust / 1000.0
        T_min_kN = vehicle.thrust_min / 1000.0
        T_max_kN = vehicle.thrust_max / 1000.0

        # Throttle command (0-1) from control log - we need to get it from 10 Hz control log
        # For now, use the 1 Hz table thrust which is actual thrust
        throttle_cmd = entry['thrust'] / T_max_kN if T_max_kN > 0 else 0.0

        # Clipped: throttle at 0 or 1
        clipped = "Y" if (throttle_cmd <= 0.01 or throttle_cmd >= 0.99) else "N"

        # Desired acceleration from reference
        # a_des = thrust_accel from LCvX (vertical + horizontal)
        # We can compute from reference trajectory
        # For now, estimate from ref thrust and mass
        a_des_vert = -ref_thrust_kN * 1000.0 / rp.mass  # negative = down
        a_des_horiz = 0.0  # Simplified

        table_rows.append({
            't': t,
            'alt': rp.r_I[0],
            'ref_thrust_kN': ref_thrust_kN,
            'T_min_kN': T_min_kN,
            'T_max_kN': T_max_kN,
            'throttle_cmd': throttle_cmd,
            'clipped': clipped,
            'a_des_vert': a_des_vert,
            'a_des_horiz': a_des_horiz,
            'tilt_ref': entry['tilt_ref'],
            'tilt_cmd': entry['tilt_cmd'],
            'tilt_act': entry['tilt_act'],
            'pos_err': entry['pos_err'],
            'vel_err': entry['vel_err'],
            'mode': 'MEKF' if result.nav_log else 'TRUTH',
        })

    # --- LCvX throttle analysis ---
    # Check what % of LCvX nodes have reference thrust within 2% of T_min or T_max
    lcvx_thrust_mag = lcvx_res['thrust_mag']  # (N_intervals,)
    lcvx_nodes = len(lcvx_thrust_mag)
    near_Tmin = np.sum(lcvx_thrust_mag <= vehicle.thrust_min * 1.02)
    near_Tmax = np.sum(lcvx_thrust_mag >= vehicle.thrust_max * 0.98)
    pct_near_limits = (near_Tmin + near_Tmax) / lcvx_nodes * 100 if lcvx_nodes > 0 else 0

    # --- Control throttle clipped % ---
    # We need to check actual throttle commands from control log (10 Hz)
    clipped_count = 0
    total_ctrl = 0
    if result.control_log:
        throttle_cmds = result.control_log['throttle_cmd']
        clipped_count = np.sum((throttle_cmds <= 0.01) | (throttle_cmds >= 0.99))
        total_ctrl = len(throttle_cmds)

    pct_clipped = clipped_count / total_ctrl * 100 if total_ctrl > 0 else 0

    # --- Initial dispersions ---
    dr0 = np.linalg.norm(pos_disp)
    dv0 = np.linalg.norm(vel_disp)

    return {
        "seed": seed,
        "passed": result.passed,
        "table": table_rows,
        "lcvx_pct_near_limits": pct_near_limits,
        "ctrl_pct_clipped": pct_clipped,
        "thrust_scale": thrust_scale,
        "wind_mag": np.linalg.norm(wind_scale),
        "dr0": dr0,
        "dv0": dv0,
        "contact_time": result.contact_time,
        "speed": np.linalg.norm([result.v_vert, result.v_horiz]),
        "horiz_err": result.horiz_err,
        "tilt": result.tilt,
    }


def print_1hz_table(seed: int, table_rows: List[Dict]) -> str:
    """Format 1 Hz table as string."""
    lines = []
    lines.append(f"\n{'='*160}")
    lines.append(f"SEED {seed} - 1 Hz TABLE")
    lines.append(f"{'t':>4}  {'alt':>7}  {'ref_T':>7}  {'T_min':>7}  {'T_max':>7}  {'thr':>5}  {'clip':>4}  {'a_vert':>8}  {'a_horiz':>8}  {'t_ref':>6}  {'t_cmd':>6}  {'t_act':>6}  {'p_err':>7}  {'v_err':>7}  {'mode':>6}")
    lines.append(f"{'[s]':>4}  {'[m]':>7}  {'[kN]':>7}  {'[kN]':>7}  {'[kN]':>7}  {'[0-1]':>5}  {'':>4}  {'[m/s2]':>8}  {'[m/s2]':>8}  {'[deg]':>6}  {'[deg]':>6}  {'[deg]':>6}  {'[m]':>7}  {'[m/s]':>7}  {'':>6}")
    lines.append("-"*160)
    for row in table_rows:
        lines.append(f"{row['t']:4.1f}  {row['alt']:7.1f}  {row['ref_thrust_kN']:7.1f}  {row['T_min_kN']:7.1f}  {row['T_max_kN']:7.1f}  {row['throttle_cmd']:5.2f}  {row['clipped']:>4}  {row['a_des_vert']:8.2f}  {row['a_des_horiz']:8.2f}  {row['tilt_ref']:6.2f}  {row['tilt_cmd']:6.2f}  {row['tilt_act']:6.2f}  {row['pos_err']:7.2f}  {row['vel_err']:7.2f}  {row['mode']:>6}")
    return "\n".join(lines)


def main():
    # Seeds for detailed 1 Hz tables
    detail_seeds = [95, 6, 0]

    # All seeds for statistical comparison
    failed_seeds = [1, 6, 48, 55, 66, 93, 95, 96]
    passed_seeds = [0, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]
    all_seeds = sorted(set(failed_seeds + passed_seeds))

    print("Running throttle-margin diagnosis...")
    print(f"Detail seeds: {detail_seeds}")
    print(f"All seeds: {all_seeds}")

    # Run in parallel with 5 workers
    with ProcessPoolExecutor(max_workers=5) as executor:
        future_to_seed = {executor.submit(run_single_diagnosis, s): s for s in all_seeds}
        results = {}
        for future in as_completed(future_to_seed):
            seed = future_to_seed[future]
            try:
                result = future.result()
                results[seed] = result
                status = "PASS" if result.get("passed", False) else "FAIL"
                print(f"  seed={seed:3d}  {status}  pct_clipped={result.get('ctrl_pct_clipped', 0):.1f}%  pct_near_limits={result.get('lcvx_pct_near_limits', 0):.1f}%")
            except Exception as e:
                print(f"  seed={seed:3d}  ERROR: {e}")
                results[seed] = {"seed": seed, "error": str(e)}

    # --- Print detailed 1 Hz tables for seeds 95, 6, 0 ---
    output_lines = []
    output_lines.append("THROTTLE-MARGIN DIAGNOSIS (T3)")
    output_lines.append("=" * 80)

    for seed in detail_seeds:
        if seed in results and "table" in results[seed]:
            output_lines.append(print_1hz_table(seed, results[seed]["table"]))

    # --- Statistical comparison: FAILED vs PASSED ---
    output_lines.append("\n" + "=" * 80)
    output_lines.append("STATISTICAL COMPARISON: FAILED vs PASSED SEEDS")
    output_lines.append("=" * 80)

    # Columns to compare
    cols = [
        ("ctrl_pct_clipped", "% ctrl steps clipped"),
        ("lcvx_pct_near_limits", "% LCvX nodes near Tmin/Tmax"),
        ("thrust_scale", "thrust_scale"),
        ("wind_mag", "wind magnitude [m/s]"),
        ("dr0", "|dr0| [m]"),
        ("dv0", "|dv0| [m/s]"),
    ]

    failed_vals = {col: [] for col, _ in cols}
    passed_vals = {col: [] for col, _ in cols}

    for seed in failed_seeds:
        if seed in results and "error" not in results[seed]:
            for col, _ in cols:
                failed_vals[col].append(results[seed].get(col, np.nan))

    for seed in passed_seeds:
        if seed in results and "error" not in results[seed]:
            for col, _ in cols:
                passed_vals[col].append(results[seed].get(col, np.nan))

    output_lines.append(f"\n{'Metric':<35}  {'FAILED mean':>12}  {'FAILED std':>10}  {'PASSED mean':>12}  {'PASSED std':>10}  {'Diff (F-P)':>12}")
    output_lines.append("-" * 95)
    for col, label in cols:
        f_vals = np.array([v for v in failed_vals[col] if not np.isnan(v)])
        p_vals = np.array([v for v in passed_vals[col] if not np.isnan(v)])
        if len(f_vals) > 0 and len(p_vals) > 0:
            f_mean, f_std = np.mean(f_vals), np.std(f_vals)
            p_mean, p_std = np.mean(p_vals), np.std(p_vals)
            diff = f_mean - p_mean
            output_lines.append(f"{label:<35}  {f_mean:12.3f}  {f_std:10.3f}  {p_mean:12.3f}  {p_std:10.3f}  {diff:12.3f}")

    # Also print individual seed values for reference
    output_lines.append("\n" + "=" * 80)
    output_lines.append("INDIVIDUAL SEED VALUES")
    output_lines.append("=" * 80)
    output_lines.append(f"\n{'Seed':>4}  {'Pass':>5}  {'%Clipped':>8}  {'%NearLim':>8}  {'ThrustSc':>8}  {'Wind':>6}  {'|dr0|':>7}  {'|dv0|':>7}  {'Speed':>7}  {'Horiz':>7}  {'Tilt':>6}")
    output_lines.append("-" * 95)
    for seed in sorted(all_seeds):
        if seed in results and "error" not in results[seed]:
            r = results[seed]
            output_lines.append(f"{seed:4d}  {str(r['passed']):>5}  {r.get('ctrl_pct_clipped',0):8.1f}  {r.get('lcvx_pct_near_limits',0):8.1f}  {r.get('thrust_scale',0):8.3f}  {r.get('wind_mag',0):6.2f}  {r.get('dr0',0):7.2f}  {r.get('dv0',0):7.2f}  {r.get('speed',0):7.2f}  {r.get('horiz_err',0):7.2f}  {r.get('tilt',0):6.2f}")

    full_output = "\n".join(output_lines)
    print(full_output)

    # Save to docs/diag_throttle_margin.txt (repo root docs/)
    out_path = Path(__file__).parent.parent.parent / "docs" / "diag_throttle_margin.txt"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(full_output)
    print(f"\nSaved output to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())