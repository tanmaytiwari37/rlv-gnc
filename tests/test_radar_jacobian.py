"""
Radar altimeter measurement Jacobian (H_rho) check.

Compares the analytic H_rho used by MEKF15.update_radar (production code,
MEKF15.radar_jacobian in src/rlv_gnc/navigation/mekf15.py) against central
finite differences of the radar measurement model

    rho = h / c,  h = r_I[0] (altitude, UEN x = up),  c = C_IB[0, 0] = cos(tilt)

perturbing the MEKF error state e = x_true - x_est
(q_true = q_est (x) dq(dtheta)) component by component.

States: tilt {2, 10, 25} deg x {pitch (y), yaw (z)} x altitude {50, 1000} m
(6 states). Pass if max relative error < 1e-5. Errors are printed.
"""

from __future__ import annotations

import numpy as np

from rlv_gnc.core.config import SensorConfig
from rlv_gnc.core.quaternion import quat_mul, quat_normalize, quat_to_dcm
from rlv_gnc.navigation.mekf15 import MEKF15, MEKFState, create_mekf15

EPS = 1e-6  # central finite-difference step
TILTS_DEG = (2.0, 10.0, 25.0)
AXES = ("pitch", "yaw")  # pitch = rotation about y, yaw = rotation about z
ALTITUDES_M = (50.0, 1000.0)
REL_TOL = 1e-5
ABS_TOL_ZERO = 1e-8  # FD must be ~0 where analytic H is ~0


def _quat_from_tilt(tilt_deg: float, axis: str) -> np.ndarray:
    """Unit quaternion (scalar-first) for a pure tilt about pitch (y) or yaw (z)."""
    half = np.deg2rad(tilt_deg) / 2.0
    ct, st = np.cos(half), np.sin(half)
    if axis == "pitch":
        return np.array([ct, 0.0, st, 0.0])
    return np.array([ct, 0.0, 0.0, st])


def _radar_rho(q: np.ndarray, r_I: np.ndarray) -> float:
    """Radar slant range rho = h / C_IB[0, 0] (same model as MEKF15)."""
    c = quat_to_dcm(q)[0, 0]
    if abs(c) < 1e-6:
        return 0.0
    return float(r_I[0] / c)


def _perturb(state: MEKFState, idx: int, eps: float) -> MEKFState:
    """Return state perturbed in error-state component idx by eps."""
    p = state.copy()
    if idx < 3:
        p.r_I = p.r_I.copy()
        p.r_I[idx] += eps
    elif idx < 6:
        p.v_I = p.v_I.copy()
        p.v_I[idx - 3] += eps
    elif idx < 9:
        dtheta = np.zeros(3)
        dtheta[idx - 6] = eps
        dq = quat_normalize(np.array([1.0, *(0.5 * dtheta)]))
        p.q_IB = quat_normalize(quat_mul(p.q_IB, dq))
    elif idx < 12:
        p.b_a = p.b_a.copy()
        p.b_a[idx - 9] += eps
    else:
        p.b_g = p.b_g.copy()
        p.b_g[idx - 12] += eps
    return p


def _fd_jacobian(state: MEKFState, eps: float = EPS) -> np.ndarray:
    """Central finite-difference Jacobian of rho w.r.t. the 15 error states."""
    H = np.zeros((1, 15))
    for i in range(15):
        p_plus = _perturb(state, i, +eps)
        p_minus = _perturb(state, i, -eps)
        rho_plus = _radar_rho(p_plus.q_IB, p_plus.r_I)
        rho_minus = _radar_rho(p_minus.q_IB, p_minus.r_I)
        H[0, i] = (rho_plus - rho_minus) / (2.0 * eps)
    return H


def _state(mekf: MEKF15, tilt_deg: float, axis: str, h: float) -> MEKFState:
    return mekf.initialize(
        r_I=np.array([h, 0.0, 0.0]),
        v_I=np.zeros(3),
        q_IB=_quat_from_tilt(tilt_deg, axis),
    )


def test_radar_jacobian_matches_finite_differences() -> None:
    """H_rho analytic vs central FD at 6 states; max relative error < 1e-5."""
    mekf = create_mekf15(SensorConfig())

    max_rel_err = 0.0
    print("\nRadar Jacobian H_rho: analytic (MEKF15.radar_jacobian) vs central FD (eps=1e-6)")
    print(f"{'tilt [deg]':>10} {'axis':>7} {'h [m]':>9} {'max rel err':>14} {'H_an nonzero':>15}")
    print("-" * 64)

    for tilt in TILTS_DEG:
        for axis in AXES:
            for h in ALTITUDES_M:
                state = _state(mekf, tilt, axis, h)
                H_an = mekf.radar_jacobian(state)
                H_fd = _fd_jacobian(state)

                abs_err = np.abs(H_an - H_fd)
                mask = np.abs(H_an) > 1e-12
                if np.any(mask):
                    rel_err = float(
                        np.max(np.abs(H_an[mask] - H_fd[mask]) / np.abs(H_an[mask]))
                    )
                else:
                    rel_err = 0.0
                max_rel_err = max(max_rel_err, rel_err)

                # Entries where analytic H is ~0 must be ~0 in FD too.
                if np.any(~mask):
                    assert float(np.max(abs_err[~mask])) < ABS_TOL_ZERO

                print(
                    f"{tilt:10.1f} {axis:>7} {h:9.0f} {rel_err:14.3e} {int(np.count_nonzero(mask)):>15}"
                )

    print("-" * 64)
    print(f"Max relative error over all 6 states: {max_rel_err:.3e} (tolerance {REL_TOL})")

    assert max_rel_err < REL_TOL, (
        f"Radar Jacobian mismatch: max rel err {max_rel_err:.3e} >= {REL_TOL}"
    )
