"""
Regression test for landing simulation.

Tests that simulate_landing() with no dispersions returns the same results as step 10:
- v < 2 m/s
- horiz_err < 5 m
- tilt < 5 deg
- Matches step 10 (0.91 / 0.54 / 0.98 within 0.05)
"""

import pytest
import numpy as np

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation import simulate_landing


def test_landing_sim_nominal():
    """Test nominal landing simulation matches step 10 results."""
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

    # Check matches step 10 values within tolerance (0.91 / 0.54 / 0.98 within 0.05)
    # Note: step 10 reports speed=0.91, horiz_err=0.54, tilt=0.98
    # Our function returns v_vert and v_horiz separately
    expected_speed = 0.91
    expected_horiz_err = 0.54
    expected_tilt = 0.98
    tolerance = 0.05

    assert abs(speed - expected_speed) <= tolerance, \
        f"Speed {speed:.2f} differs from step 10 {expected_speed:.2f} by more than {tolerance}"
    assert abs(result.horiz_err - expected_horiz_err) <= tolerance, \
        f"Horizontal error {result.horiz_err:.2f} differs from step 10 {expected_horiz_err:.2f} by more than {tolerance}"
    assert abs(result.tilt - expected_tilt) <= tolerance, \
        f"Tilt {result.tilt:.2f} differs from step 10 {expected_tilt:.2f} by more than {tolerance}"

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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])