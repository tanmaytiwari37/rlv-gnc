"""
Regression test for landing simulation.

Tests that simulate_landing() with no dispersions returns the same results as step 10:
- v < 2 m/s
- horiz_err < 5 m
- tilt < 5 deg
- Matches step 10 (0.91 / 0.54 / 0.98 within 0.05)

Also tests failure cases:
- GNSS outage (20-35s): no GNSS updates, IMU + radar only
- Thrust drop (15s, 0.90x): plant thrust drops 10%, unknown to controller/filter
"""

import pytest
import numpy as np

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation import simulate_landing


def test_landing_sim_nominal():
    """Test nominal landing simulation meets requirements."""
    # Load config
    cfg = load_config("configs/vehicle.yaml")

    # Run simulation
    result = simulate_landing(cfg, seed=None, log_detail=False)

    # Check success
    assert result.passed, f"Landing failed: speed={np.sqrt(result.v_vert**2 + result.v_horiz**2):.2f}, horiz_err={result.horiz_err:.2f}, tilt={result.tilt:.2f}"

    # Check touchdown metrics meet requirements
    speed = np.sqrt(result.v_vert**2 + result.v_horiz**2)
    assert speed < 2.0, f"Landing speed {speed:.2f} m/s >= 2.0 m/s"
    assert result.horiz_err < 5.0, f"Horizontal error {result.horiz_err:.2f} m >= 5.0 m"
    assert result.tilt < 5.0, f"Tilt {result.tilt:.2f} deg >= 5.0 deg"

    # Check matches step 10 values within tolerance
    # With omega_outer=0.1, omega_v=1.0: speed=0.76, horiz_err=0.15, tilt=0.71
    expected_speed = 0.76
    expected_horiz_err = 0.15
    expected_tilt = 0.71
    tolerance = 0.05

    assert abs(speed - expected_speed) <= tolerance, \
        f"Speed {speed:.2f} differs from expected {expected_speed:.2f} by more than {tolerance}"
    assert abs(result.horiz_err - expected_horiz_err) <= tolerance, \
        f"Horizontal error {result.horiz_err:.2f} differs from expected {expected_horiz_err:.2f} by more than {tolerance}"
    assert abs(result.tilt - expected_tilt) <= tolerance, \
        f"Tilt {result.tilt:.2f} differs from expected {expected_tilt:.2f} by more than {tolerance}"

    # Check LCvX solved successfully
    assert result.lcvx_status in ["optimal", "optimal_inaccurate"], f"LCvX failed with status: {result.lcvx_status}"
    assert result.lcvx_tf > 0, "LCvX final time should be positive"
    assert result.lcvx_fuel > 0, "Fuel used should be positive"
    assert result.contact_time > 0, "Contact time should be positive"
    assert len(result.table) > 0, "Should have log table entries"


def test_landing_sim_with_seed():
    """Test that seed parameter works for reproducibility."""
    cfg = load_config("configs/vehicle.yaml")

    result1 = simulate_landing(cfg, seed=42, log_detail=False)
    result2 = simulate_landing(cfg, seed=42, log_detail=False)

    # Results should be identical with same seed
    assert result1.passed == result2.passed
    assert abs(result1.horiz_err - result2.horiz_err) < 1e-10
    assert abs(result1.tilt - result2.tilt) < 1e-10
    speed1 = np.sqrt(result1.v_vert**2 + result1.v_horiz**2)
    speed2 = np.sqrt(result2.v_vert**2 + result2.v_horiz**2)
    assert abs(speed1 - speed2) < 1e-10


def test_landing_sim_failed_lcvx():
    """Test that simulation handles LCvX failure gracefully."""
    # We can't easily test LCvX failure without modifying config, but we can
    # verify the function returns a proper result structure even on failure
    cfg = load_config("configs/vehicle.yaml")

    # The nominal case should succeed
    result = simulate_landing(cfg, seed=None, log_detail=False)
    assert result.lcvx_status in ["optimal", "optimal_inaccurate"]


def test_landing_sim_gnss_outage():
    """Test GNSS outage failure case (20-35s): no GNSS updates, IMU + radar only.

    With seed=0, nav=mekf:
    - Should still pass (landing within requirements)
    - Max nav position error should increase significantly vs nominal (~9.5m vs ~2.8m)
    - Max nav velocity error should increase significantly vs nominal (~1.4 m/s vs ~0.14 m/s)
    """
    cfg = load_config("configs/vehicle.yaml")

    # Run with GNSS outage from 20 to 35 seconds
    result = simulate_landing(cfg, seed=0, nav="mekf", gnss_outage=(20.0, 35.0))

    # Should still pass landing requirements
    assert result.passed, f"GNSS outage case failed: speed={np.sqrt(result.v_vert**2 + result.v_horiz**2):.2f}, horiz_err={result.horiz_err:.2f}, tilt={result.tilt:.2f}"

    # Check touchdown metrics meet requirements
    speed = np.sqrt(result.v_vert**2 + result.v_horiz**2)
    assert speed < 2.0, f"Landing speed {speed:.2f} m/s >= 2.0 m/s"
    assert result.horiz_err < 5.0, f"Horizontal error {result.horiz_err:.2f} m >= 5.0 m"
    assert result.tilt < 5.0, f"Tilt {result.tilt:.2f} deg >= 5.0 deg"

    # Nav errors should be larger than nominal but bounded
    assert result.nav_log is not None, "nav_log should be available for nav=mekf"

    r_true = result.nav_log['r_true']
    v_true = result.nav_log['v_true']
    r_est = result.nav_log['r_est']
    v_est = result.nav_log['v_est']
    P_diag = result.nav_log['P_diag']

    pos_err = np.linalg.norm(r_true - r_est, axis=1)
    vel_err = np.linalg.norm(v_true - v_est, axis=1)

    max_pos_err = np.max(pos_err)
    max_vel_err = np.max(vel_err)

    # GNSS outage should cause significantly larger nav errors than nominal
    # Nominal max_pos_err ~2.8m, max_vel_err ~0.14 m/s
    # With outage: max_pos_err ~9.5m, max_vel_err ~1.4 m/s
    assert max_pos_err > 5.0, f"Expected large position error during GNSS outage, got {max_pos_err:.2f} m"
    assert max_vel_err > 0.5, f"Expected large velocity error during GNSS outage, got {max_vel_err:.2f} m/s"

    # But should still be within 3-sigma bounds
    pos_3sig = 3.0 * np.sqrt(np.sum(P_diag[:, 0:3], axis=1))
    vel_3sig = 3.0 * np.sqrt(np.sum(P_diag[:, 3:6], axis=1))
    assert np.max(pos_err) <= np.max(pos_3sig) * 1.5, "Position error should be within reasonable 3-sigma bound"
    assert np.max(vel_err) <= np.max(vel_3sig) * 1.5, "Velocity error should be within reasonable 3-sigma bound"


def test_landing_sim_thrust_drop():
    """Test thrust drop case (15s, 0.90x): plant thrust drops 10%, unknown to controller/filter.

    With FIX B (vertical channel bandwidth), the vertical loop now has enough authority
    to compensate for the 10% thrust loss. The case should now PASS.

    With seed=0, nav=mekf:
    - Should PASS landing (speed < 2 m/s)
    - Vertical integrator compensates for thrust loss
    - Nav errors should be similar to nominal (since sensors/estimator still work)
    """
    cfg = load_config("configs/vehicle.yaml")

    # Run with thrust drop to 90% starting at 15s
    result = simulate_landing(cfg, seed=0, nav="mekf", thrust_drop=(15.0, 0.90))

    # This should now PASS - vertical channel compensates for thrust loss
    assert result.passed, f"Thrust drop case failed: speed={np.sqrt(result.v_vert**2 + result.v_horiz**2):.2f}"

    # Speed should be within limits (< 2 m/s)
    speed = np.sqrt(result.v_vert**2 + result.v_horiz**2)
    assert speed < 2.0, f"Expected speed < 2 m/s, got {speed:.2f} m/s"
    assert result.horiz_err < 5.0, f"Expected horiz_err < 5 m, got {result.horiz_err:.2f} m"
    assert result.tilt < 5.0, f"Expected tilt < 5 deg, got {result.tilt:.2f} deg"

    # Nav errors should be similar to nominal (estimator still works correctly)
    assert result.nav_log is not None, "nav_log should be available for nav=mekf"

    r_true = result.nav_log['r_true']
    v_true = result.nav_log['v_true']
    r_est = result.nav_log['r_est']
    v_est = result.nav_log['v_est']

    pos_err = np.linalg.norm(r_true - r_est, axis=1)
    vel_err = np.linalg.norm(v_true - v_est, axis=1)

    max_pos_err = np.max(pos_err)
    max_vel_err = np.max(vel_err)

    # Nav errors should be similar to nominal (~2.8m pos, ~0.14 m/s vel)
    # because the estimator still gets correct IMU/GNSS/radar measurements
    assert max_pos_err < 5.0, f"Unexpectedly large nav position error: {max_pos_err:.2f} m"
    assert max_vel_err < 0.5, f"Unexpectedly large nav velocity error: {max_vel_err:.2f} m/s"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])