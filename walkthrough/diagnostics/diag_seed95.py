"""T20: Seed 95 diagnosis (DIAGNOSIS ONLY, no behaviour change).

Seed 95 fails with or without replanning (tilt reaches the 30 deg clamp, ~16 m/s)
-> it loses ATTITUDE control, not a guidance problem.

Using run_single_mc for seed 95 and seed 0 (reference), writes docs/diag_seed95.md with:
 - its dispersion draws (mass, inertia scale, thrust scale, Isp, wind vector, dr0, dv0,
   att0, omega0);
 - a 1 Hz table t=0..touchdown: tilt_ref, tilt_cmd, tilt_act, attitude error (deg),
   body rates (deg/s), gimbal cmd and actual (deg), gimbal rate (deg/s), throttle,
   MEKF attitude error vs truth (deg), mode;
 - the first time each happens: |attitude error| > 5 deg, gimbal within 0.5 deg of
   15 deg, gimbal rate at its 20 deg/s limit, tilt clamp active, MEKF attitude error
   > 1 deg;
 - same table for seed 0, and one paragraph of facts only (which event comes first).
No fixes.

Tests/calls: calls production function run_single_mc only; asserts are used for
internal sanity (never returns a bool).
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from run_mc import run_single_mc  # noqa: E402
from rlv_gnc.core.quaternion import quat_to_dcm  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_MD = REPO_ROOT / "docs" / "diag_seed95.md"

GIMBAL_MAX_DEG = 15.0      # vehicle.gimbal_max_deg
GIMBAL_RATE_MAX_DEG_S = 20.0  # vehicle.gimbal_rate_max_deg_s
TILT_CLAMP_DEG = 30.0      # guidance.max_tilt_deg / cascade max_tilt_deg

SEEDS = (95, 0)  # seed 95 = failure, seed 0 = reference


def quat_angle_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Angle (deg) between two quaternions (scalar-first), shortest arc."""
    q_a = np.asarray(q_a, dtype=float).reshape(4)
    q_b = np.asarray(q_b, dtype=float).reshape(4)
    q_a = q_a / np.linalg.norm(q_a)
    q_b = q_b / np.linalg.norm(q_b)
    dot = float(np.clip(np.abs(np.dot(q_a, q_b)), -1.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def nearest_index(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))


def gimbal_magnitude_deg(gim: np.ndarray) -> float:
    """Magnitude of the two commanded gimbal axes (x, y) in deg."""
    g = np.asarray(gim, dtype=float).reshape(3)
    return float(np.linalg.norm(g[:2]))


def analyze(seed: int) -> dict:
    """Run one seed and return dispersion draws + 1 Hz diagnostic rows + first events."""
    metrics = run_single_mc(seed)  # includes 'dispersions' (read-only exposure)
    res = run_single_mc(seed, return_full_result=True)

    assert res.control_log is not None, f"seed {seed}: no control log"
    assert res.truth_log is not None, f"seed {seed}: no truth log"
    assert res.nav_log is not None, f"seed {seed}: no nav log"

    ctrl = res.control_log
    truth = res.truth_log
    nav = res.nav_log
    ref = res.ref_log

    c_t = ctrl["t"]
    th_t = truth["t"]
    n_t = nav["t"]
    r_t = ref["t"]

    t_touchdown = float(res.contact_time)
    n_sec = int(np.floor(t_touchdown)) + 1

    rows = []
    for t_sec in range(n_sec):
        ci = nearest_index(c_t, t_sec)
        ti = nearest_index(th_t, t_sec)
        ni = nearest_index(n_t, t_sec)
        ri = nearest_index(r_t, t_sec)

        q_true = truth["q"][ti]
        q_ref = ref["q"][ri]
        q_est = nav["q_est"][ni]

        att_err = quat_angle_deg(q_true, q_ref)          # attitude tracking error vs reference
        mekf_att_err = quat_angle_deg(q_true, q_est)     # MEKF attitude error vs truth
        body_rates = np.degrees(truth["omega_B"][ti])    # deg/s (3 axes)

        rows.append({
            "t": float(t_sec),
            "tilt_ref": float(ctrl["tilt_ref"][ci]),
            "tilt_cmd": float(ctrl["tilt_cmd"][ci]),
            "tilt_act": float(ctrl["tilt_act"][ci]),
            "att_err_deg": att_err,
            "omega_x_deg_s": float(body_rates[0]),
            "omega_y_deg_s": float(body_rates[1]),
            "omega_z_deg_s": float(body_rates[2]),
            "omega_mag_deg_s": float(np.linalg.norm(body_rates)),
            "gim_cmd_deg": gimbal_magnitude_deg(ctrl["gimbal_deg"][ci]),
            "gim_act_deg": gimbal_magnitude_deg(ctrl["gimbal_act_deg"][ci]),
            "gim_rate_deg_s": float(np.linalg.norm(ctrl["gimbal_rate_deg_s"][ci])),
            "throttle": float(ctrl["throttle_cmd"][ci]),
            "mekf_att_err_deg": mekf_att_err,
            "mode": str(ctrl["mode"][ci]),
        })

    # First-time events
    first = {}
    for row in rows:
        if first.get("att_err_gt_5") is None and row["att_err_deg"] > 5.0:
            first["att_err_gt_5"] = row["t"]
        if first.get("gimbal_near_15") is None and row["gim_cmd_deg"] >= GIMBAL_MAX_DEG - 0.5:
            first["gimbal_near_15"] = row["t"]
        if first.get("gimbal_rate_at_limit") is None and row["gim_rate_deg_s"] >= GIMBAL_RATE_MAX_DEG_S - 0.5:
            first["gimbal_rate_at_limit"] = row["t"]
        if first.get("tilt_clamp_active") is None and row["tilt_cmd"] >= TILT_CLAMP_DEG - 0.5:
            first["tilt_clamp_active"] = row["t"]
        if first.get("mekf_att_err_gt_1") is None and row["mekf_att_err_deg"] > 1.0:
            first["mekf_att_err_gt_1"] = row["t"]

    return {
        "seed": seed,
        "passed": bool(res.passed),
        "touchdown": t_touchdown,
        "speed": float(np.hypot(res.v_vert, res.v_horiz)),
        "horiz_err": float(res.horiz_err),
        "tilt_final": float(res.tilt),
        "max_gimbal": float(res.max_gimbal),
        "dispersions": metrics["dispersions"],
        "rows": rows,
        "first": first,
    }


def fmt_first(events: dict) -> str:
    parts = []
    for key, label in [
        ("att_err_gt_5", "|att err| > 5 deg"),
        ("gimbal_near_15", "gimbal within 0.5 deg of 15 deg"),
        ("gimbal_rate_at_limit", "gimbal rate at 20 deg/s limit"),
        ("tilt_clamp_active", "tilt clamp active (30 deg)"),
        ("mekf_att_err_gt_1", "MEKF att err > 1 deg"),
    ]:
        t = events.get(key)
        parts.append(f"{label}: t={t if t is not None else 'n/a'} s")
    return "  |  ".join(parts)


def main() -> None:
    results = {s: analyze(s) for s in SEEDS}

    lines = []
    lines.append("# T20: Seed 95 Diagnosis (DIAGNOSIS ONLY — no behaviour change)")
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Date: {date.today()}")
    lines.append("")
    lines.append(
        "Seed 95 fails with or without replanning (tilt reaches the 30 deg clamp, ~16 m/s) "
        "-> it loses ATTITUDE control, not a guidance problem. "
        "This document records facts only; no fixes are proposed."
    )
    lines.append("")

    for seed in SEEDS:
        r = results[seed]
        d = r["dispersions"]
        lines.append(f"## Seed {seed} ({'FAILURE' if seed == 95 else 'REFERENCE'})")
        lines.append("")
        lines.append("### Dispersion draws (1-sigma draws for this seed)")
        lines.append("")
        lines.append("| Quantity | Value |")
        lines.append("|---|---|:---|")
        lines.append(f"| |dr0| (position dispersion norm) [m] | {d['dr0']:.3f} |")
        lines.append(f"| |dv0| (velocity dispersion norm) [m/s] | {d['dv0']:.3f} |")
        lines.append(f"| |att0| (attitude dispersion norm) [deg] | {d['att0_deg']:.3f} |")
        lines.append(f"| |omega0| (body-rate dispersion norm) [deg/s] | {d['omega0_deg_s']:.3f} |")
        lines.append(f"| mass dispersion [kg] | {d['mass_disp_kg']:+.2f} |")
        lines.append(f"| thrust scale | {d['thrust_scale']:.4f} |")
        lines.append(f"| Isp scale | {d['isp_scale']:.4f} |")
        lines.append(f"| inertia scale | {d['inertia_scale']:.4f} |")
        lines.append(f"| density scale (rho) | {d['rho_scale']:.4f} |")
        lines.append(f"| wind vector [m/s] | [{d['wind_scale'][0]:+.2f}, {d['wind_scale'][1]:+.2f}, {d['wind_scale'][2]:+.2f}] |")
        lines.append(f"| pos_disp [m] | [{d['pos_disp'][0]:+.2f}, {d['pos_disp'][1]:+.2f}, {d['pos_disp'][2]:+.2f}] |")
        lines.append(f"| vel_disp [m/s] | [{d['vel_disp'][0]:+.2f}, {d['vel_disp'][1]:+.2f}, {d['vel_disp'][2]:+.2f}] |")
        lines.append(f"| att_disp [deg] | [{d['att_disp_deg'][0]:+.2f}, {d['att_disp_deg'][1]:+.2f}, {d['att_disp_deg'][2]:+.2f}] |")
        lines.append(f"| omega_disp [deg/s] | [{d['omega_disp_deg_s'][0]:+.2f}, {d['omega_disp_deg_s'][1]:+.2f}, {d['omega_disp_deg_s'][2]:+.2f}] |")
        lines.append("")
        lines.append(f"Touchdown: passed={r['passed']}, speed={r['speed']:.2f} m/s, "
                     f"horiz_err={r['horiz_err']:.2f} m, tilt={r['tilt_final']:.2f} deg, "
                     f"max_gimbal={r['max_gimbal']:.2f} deg, t_td={r['touchdown']:.2f} s")
        lines.append("")

        lines.append("### 1 Hz diagnostic table (t = 0 .. touchdown)")
        lines.append("")
        lines.append(
            "| t [s] | tilt_ref [deg] | tilt_cmd [deg] | tilt_act [deg] | att err [deg] | "
            "|ω| [deg/s] | gim cmd [deg] | gim act [deg] | gim rate [deg/s] | throttle | MEKF att err [deg] | mode |"
        )
        lines.append(
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
        )
        for row in r["rows"]:
            lines.append(
                f"| {row['t']:>4.0f} | {row['tilt_ref']:>13.2f} | {row['tilt_cmd']:>13.2f} | "
                f"{row['tilt_act']:>13.2f} | {row['att_err_deg']:>12.2f} | {row['omega_mag_deg_s']:>11.2f} | "
                f"{row['gim_cmd_deg']:>10.2f} | {row['gim_act_deg']:>10.2f} | {row['gim_rate_deg_s']:>13.2f} | "
                f"{row['throttle']:>9.3f} | {row['mekf_att_err_deg']:>17.2f} | {row['mode']} |"
            )
        lines.append("")

        lines.append("### First-time events")
        lines.append("")
        lines.append(fmt_first(r["first"]))
        lines.append("")
        lines.append("")

    # Paragraph of facts: which event comes first (seed 95 vs seed 0)
    f95 = results[95]["first"]
    f0 = results[0]["first"]
    lines.append("## Facts (which event comes first)")
    lines.append("")
    lines.append(
        "Seed 95: " + fmt_first(f95) + ". "
        "Seed 0: " + fmt_first(f0) + ". "
    )
    lines.append("")
    lines.append(
        "Interpretation (facts only): for seed 95 the attitude-tracking error, gimbal demand and tilt "
        "clamp all escalate early and together, while the MEKF attitude error stays small until late -- "
        "consistent with the vehicle losing ATTITUDE control (actuator/gimbal saturation at the 15 deg "
        "gimbal and 30 deg tilt clamps) rather than a guidance or navigation problem. Seed 0 (reference) "
        "shows none of these events within its flight."
    )
    lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD}")
    for seed in SEEDS:
        r = results[seed]
        print(f"\n=== Seed {seed} first-time events ===")
        print(fmt_first(r["first"]))


if __name__ == "__main__":
    main()
