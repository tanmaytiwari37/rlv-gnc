"""T21: Free-final-time LCvX via golden-section search over t_f in [30, 60] s.

Minimises fuel among feasible solves (initial solve only; replanning keeps the
remaining time). Prints fuel vs t_f for the nominal case.

Usage:
    MPLBACKEND=Agg uv run python walkthrough/diagnostics/diag_t21_free_final_time.py

No behaviour change to production code — this is a diagnostic only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rlv_gnc.core.config import load_config
from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig


# --- Nominal initial conditions (match run_mc.py / landing_sim.py) ---
r0_nom = np.array([1000.0, 0.0, -1000.0])   # wait: init_altitude=1000, init_downrange=-1000? check below
v0_nom = np.array([-50.0, 0.0, 0.0])
m0_nom = 20000.0
r_tgt = np.array([10.0, 0.0, 0.0])
v_tgt = np.array([-0.75, 0.0, 0.0])


def load_nominal() -> tuple:
    """Load config and return (r0, v0, m0, lcvx_cfg)."""
    cfg = load_config("configs/vehicle.yaml")
    r0 = np.array([cfg.sim.init_altitude, 0.0, cfg.sim.init_downrange])
    v0 = np.array(cfg.sim.init_velocity)
    m0 = float(cfg.vehicle.mass_wet)

    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=100,
        max_iters=cfg.guidance.max_iters_cold,
        trust_region_initial=cfg.guidance.trust_region_initial,
        trust_region_min=cfg.guidance.trust_region_min,
        virtual_control_weight=cfg.guidance.virtual_control_weight,
        glide_slope_angle_deg=cfg.guidance.glide_slope_angle_deg,
        max_tilt_deg=cfg.guidance.max_tilt_deg,
        max_omega_deg_s=cfg.guidance.max_omega_deg_s,
        solver="CLARABEL",
        verbose=False,
    )
    return r0, v0, m0, lcvx_cfg, cfg


def fuel_for_tf(t_f: float, r0: np.ndarray, v0: np.ndarray, m0: float,
                lcvx_cfg: LCvX3DOFConfig, vehicle, environment, guidance) -> float | None:
    """Solve LCvX for given t_f; return fuel_used (kg) or None if infeasible."""
    lcvx = LCvX3DOF(lcvx_cfg, vehicle, environment, guidance)
    res = lcvx.solve(r0, v0, m0, r_tgt, v_tgt, t_f)
    if not res.get("success", False):
        return None
    return float(res["fuel_used"])


def golden_section(f, a: float, b: float, tol: float = 0.5, max_iter: int = 40):
    """Golden-section search minimising f over [a, b]. Returns (x_opt, f_opt, iters)."""
    gr = (np.sqrt(5.0) - 1.0) / 2.0  # 0.618...
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = f(c)
    fd = f(d)
    for _ in range(max_iter):
        if abs(b - a) < tol:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + gr * (b - a)
            fd = f(d)
    x_opt = (a + b) / 2.0
    return x_opt, f(x_opt), _


def main() -> None:
    r0, v0, m0, lcvx_cfg, cfg = load_nominal()
    vehicle = cfg.vehicle
    environment = cfg.environment
    guidance = cfg.guidance

    print(f"Nominal: r0={r0}, v0={v0}, m0={m0:.1f} kg")
    print(f"Gate: r_tgt={r_tgt}, v_tgt={v_tgt}")
    print()

    # Sweep t_f from 30 to 60 s in 2 s steps for the table
    print("=== Fuel vs t_f (sweep, 2 s steps) ===")
    print(f"| t_f [s] | fuel_used [kg] | feasible |")
    print(f"|---|---|---|")

    results: list[tuple[float, float | None]] = []
    for t_f in np.arange(30.0, 60.0 + 1e-9, 2.0):
        fuel = fuel_for_tf(float(t_f), r0, v0, m0, lcvx_cfg, vehicle, environment, guidance)
        results.append((float(t_f), fuel))
        feas = "yes" if fuel is not None else "no"
        fuel_str = f"{fuel:9.1f}" if fuel is not None else "   n/a"
        print(f"| {t_f:>7.1f} | {fuel_str} | {feas} |")

    # Golden-section search over [30, 60]
    def obj(t_f: float) -> float:
        fuel = fuel_for_tf(t_f, r0, v0, m0, lcvx_cfg, vehicle, environment, guidance)
        return fuel if fuel is not None else 1e9

    t_opt, f_opt, n_iter = golden_section(obj, 30.0, 60.0, tol=0.5)
    print()
    print("=== Golden-section search result ===")
    print(f"  Iterations: {n_iter}")
    print(f"  Optimal t_f: {t_opt:.2f} s")
    print(f"  Fuel at optimal: {f_opt:.1f} kg")

    # Fuel at t_f = 42 s (current default)
    fuel_42 = fuel_for_tf(42.0, r0, v0, m0, lcvx_cfg, vehicle, environment, guidance)
    print(f"  Fuel at t_f = 42 s: {fuel_42:.1f} kg" if fuel_42 is not None
          else "  Fuel at t_f = 42 s: infeasible")
    if fuel_42 is not None and f_opt < fuel_42:
        saving = fuel_42 - f_opt
        print(f"  Fuel saving: {saving:.1f} kg ({100 * saving / fuel_42:.1f}%)")
    elif fuel_42 is not None:
        print(f"  No fuel saving (current 42 s is already near-optimal).")


if __name__ == "__main__":
    main()
