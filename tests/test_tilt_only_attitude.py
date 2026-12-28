"""
Regression tests for the tilt-only (reduced-attitude) desired attitude.

Root cause of the Monte Carlo failures (docs/diag_seed95.md, addendum): a single gimballed engine
produces no roll torque, so any initial roll rate persists for the whole flight. The old desired
attitude was built with zero roll, so its attitude error contained the growing roll angle and the
pitch/yaw errors were expressed in body axes that had rolled away. All 8 failed Monte Carlo seeds
were among the 13 largest initial roll rates; seed 95 (+1.73 deg/s) had rolled ~92 deg by touchdown.

Fix: q_des = q_curr (x) q_min(e1 -> d_B), d_B = C_IB^T d_I. The roll error is zero by construction
and body x of q_des is the desired thrust direction d_I, so the tilt clamp and guidance are unchanged.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from rlv_gnc.control.cascade import tilt_only_q_des  # noqa: E402
from rlv_gnc.core.quaternion import quat_mul, quat_to_dcm  # noqa: E402


def _axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    return np.array([np.cos(angle / 2.0), *(np.sin(angle / 2.0) * axis)])


def _attitude(roll, pitch, yaw):
    """q_I<-B from yaw, pitch, roll (roll applied about body x last)."""
    return quat_mul(quat_mul(_axis_angle([0, 0, 1], yaw), _axis_angle([0, 1, 0], pitch)),
                    _axis_angle([1, 0, 0], roll))


def test_tilt_only_points_body_x_and_has_no_roll_error():
    """For any current roll, body x of q_des equals the desired direction and the roll error is zero."""
    rng = np.random.default_rng(0)
    for _ in range(1000):
        q = _attitude(rng.uniform(-np.pi, np.pi), rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4))
        d = np.array([1.0, *rng.uniform(-0.5, 0.5, 2)])
        d /= np.linalg.norm(d)
        q_des = tilt_only_q_des(q, d)

        assert abs(np.linalg.norm(q_des) - 1.0) < 1e-12
        assert np.linalg.norm(quat_to_dcm(q_des)[:, 0] - d) < 1e-12

        q_err = quat_mul(np.array([q[0], *(-q[1:])]), q_des)
        q_err *= np.sign(q_err[0])
        assert abs(2.0 * q_err[1]) < 1e-12          # roll component of the attitude error


def test_tilt_only_error_is_independent_of_roll():
    """Rolling the vehicle about its nose must not change the size of the pitch/yaw error it sees."""
    d = np.array([np.cos(np.radians(8.0)), np.sin(np.radians(8.0)), 0.0])
    sizes = []
    for roll in np.radians([0.0, 30.0, 90.0, 150.0]):
        q = _attitude(roll, np.radians(2.0), 0.0)
        q_err = quat_mul(np.array([q[0], *(-q[1:])]), tilt_only_q_des(q, d))
        q_err *= np.sign(q_err[0])
        sizes.append(np.linalg.norm(2.0 * q_err[1:]))
    assert max(sizes) - min(sizes) < 1e-9


def test_worst_monte_carlo_seed_lands():
    """Seed 95 has the largest initial roll rate in the 100-run Monte Carlo (+1.73 deg/s).

    Before the fix it hit the 30 deg tilt clamp and touched down at 17.1 m/s, 34.4 m off; it must now pass.
    """
    from run_mc import run_single_mc

    r = run_single_mc(95)
    assert r["passed"], (
        f"seed 95 failed: speed {r['speed']:.2f} m/s, horiz {r['horiz_err']:.2f} m, tilt {r['tilt']:.2f} deg"
    )
    assert r["tilt"] < 5.0
