"""
Adapter from SimulationResult to landing_view data dict.

This module converts the SimulationResult returned by simulate_landing() into the
plain-numpy dict format expected by landing_view.build_figure() and landing_view.save_html().
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..simulation.landing_sim import SimulationResult


def result_to_view_data(result: SimulationResult, seed: int | None, nav: str) -> dict[str, Any]:
    """
    Convert SimulationResult to the data dict expected by landing_view.

    Expected format (see landing_view.py module docstring):
      seed: int | None
      nav: "truth" | "mekf"
      passed: bool
      failed: list[str]  e.g. ["speed 17.1 m/s > 2", "tilt 30.7 deg > 5"]
      t_f: float
      ref:   {"t": (N,), "r": (N,3)}
      truth: {"t": (N,), "r": (N,3), "v": (N,3), "q": (N,4)}
      est:   {"t": (N,), "r": (N,3), "sigma_pos": (N,)}  optional (absent for nav="truth")
      ctrl:  {"t": (N,), "throttle": (N,), "thrust_kN": (N,), "gimbal_deg": (N,2),
              "tilt_ref": (N,), "tilt_cmd": (N,), "tilt_act": (N,)}  tilt in degrees

    Args:
        result: SimulationResult from simulate_landing()
        seed: Monte Carlo seed used (or None for custom run)
        nav: Navigation mode used ("truth" or "mekf")

    Returns:
        Dict matching the landing_view data format.
    """
    # Reference trajectory at 10 Hz
    ref_t = result.ref_log['t'] if result.ref_log else np.array([])
    ref_r = result.ref_log['r_I'] if result.ref_log else np.empty((0, 3))

    # Truth at 100 Hz (from truth_log) - we need t, r, v, q
    truth_t = result.truth_log['t'] if result.truth_log else np.array([])
    truth_r = result.truth_log['r_I'] if result.truth_log else np.empty((0, 3))
    truth_v = result.truth_log['v_I'] if result.truth_log else np.empty((0, 3))
    truth_q = result.truth_log['q'] if result.truth_log else np.empty((0, 4))

    # Navigation estimate at 50 Hz (from nav_log) - for MEKF
    est_dict = None
    if nav == "mekf" and result.nav_log:
        est_t = result.nav_log['t']
        est_r = result.nav_log['r_est']
        # Position 1-sigma from P_diag (sum of position variances)
        P_diag = result.nav_log['P_diag']
        # P_diag is (N, 15) with [pos(3), vel(3), att(3), ba(3), bg(3)]
        # Position variance = sum of first 3 diagonal elements
        sigma_pos = np.sqrt(P_diag[:, 0] + P_diag[:, 1] + P_diag[:, 2])
        est_dict = {
            't': est_t,
            'r': est_r,
            'sigma_pos': sigma_pos,
        }

    # Control at 10 Hz (sampled from 50 Hz)
    ctrl_dict = None
    if result.control_log:
        ctrl_t = result.control_log['t']
        # gimbal_deg is (N, 3) but landing_view expects (N, 2)
        gimbal_deg = result.control_log['gimbal_deg']
        if gimbal_deg.shape[1] >= 2:
            gimbal_deg_2 = gimbal_deg[:, :2]
        else:
            gimbal_deg_2 = gimbal_deg
        ctrl_dict = {
            't': ctrl_t,
            'throttle': result.control_log['throttle_cmd'],
            'thrust_kN': result.control_log['thrust_kN'],
            'gimbal_deg': gimbal_deg_2,
            'tilt_ref': result.control_log['tilt_cmd'],
            # Note: control_log has tilt_cmd but not tilt_ref; using tilt_cmd as fallback
            'tilt_cmd': result.control_log['tilt_cmd'],
            'tilt_act': result.control_log['tilt_act'],
        }

    # Failed criteria from verdict
    failed = result.verdict.get('failed_criteria', []) if result.verdict else []

    return {
        'seed': seed,
        'nav': nav,
        'passed': result.passed,
        'failed': failed,
        't_f': float(result.lcvx_tf),
        'ref': {'t': ref_t, 'r': ref_r},
        'truth': {'t': truth_t, 'r': truth_r, 'v': truth_v, 'q': truth_q},
        'est': est_dict,
        'ctrl': ctrl_dict,
        'limits': {'speed': 2.0, 'horiz': 5.0, 'tilt': 5.0},
        'pad_radius': 5.0,
    }