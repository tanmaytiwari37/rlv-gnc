"""
Unit tests for the guidance replanner (T12).

Covers the ``replan(r, v, m, t_now)`` API: success path, new reference
starting at the given state, solve-time limit, and the fallback-to-previous-
reference path on failure/timeout.

Tests call production functions only and assert (never return a bool).
"""

import numpy as np
import pytest

from rlv_gnc.core.config import EnvironmentConfig, GuidanceConfig, VehicleConfig
from rlv_gnc.guidance.replanner import GuidanceReplanner, ReplanConfig


def _configs():
    vehicle = VehicleConfig(
        mass_wet=20000.0,
        mass_dry=5000.0,
        Isp=282.0,
        thrust_max=1000000.0,
        thrust_min=0.0,
    )
    environment = EnvironmentConfig()
    guidance = GuidanceConfig()
    return vehicle, environment, guidance


def _failing_solve(*args, **kwargs):
    """Stand-in solver that always fails (used for the fallback path)."""
    return {"success": False, "status": "infeasible", "solve_time": 0.1}


def test_replan_success_from_flight_state():
    """Replan from a mid-flight state succeeds within the time limit."""
    vehicle, environment, guidance = _configs()
    replanner = GuidanceReplanner(ReplanConfig(t_f_original=42.0),
                                  vehicle, environment, guidance)

    r = np.array([800.0, 0.0, -200.0])
    v = np.array([-40.0, 0.0, -5.0])
    m = 18000.0

    result = replanner.replan(r, v, m, 10.0)

    assert result["success"] is True
    assert result["trajectory"] is not None
    assert result["solve_time"] < 1.0
    assert result["t_go"] == pytest.approx(32.0)

    # New reference starts at the given state (error < 0.01 m / m/s)
    rp = result["trajectory"].interpolate(0.0)
    np.testing.assert_allclose(rp.r_I, r, atol=0.01)
    np.testing.assert_allclose(rp.v_I, v, atol=0.01)


def test_replan_warm_start_after_first_solve():
    """Second replan uses the warm config and increments the solve count."""
    vehicle, environment, guidance = _configs()
    replanner = GuidanceReplanner(ReplanConfig(t_f_original=42.0),
                                  vehicle, environment, guidance)

    r = np.array([800.0, 0.0, -200.0])
    v = np.array([-40.0, 0.0, -5.0])
    m = 18000.0

    first = replanner.replan(r, v, m, 0.0)
    assert first["success"] is True
    assert replanner.solve_count == 1

    second = replanner.replan(r, v, m, 5.0)
    assert second["success"] is True
    assert replanner.solve_count == 2
    assert second["trajectory"] is not first["trajectory"]


def test_replan_t_go_floor():
    """t_go never drops below min_time_to_go."""
    vehicle, environment, guidance = _configs()
    replanner = GuidanceReplanner(ReplanConfig(t_f_original=42.0,
                                               min_time_to_go=8.0),
                                  vehicle, environment, guidance)

    r = np.array([200.0, 0.0, 0.0])
    v = np.array([-5.0, 0.0, 0.0])
    m = 18000.0

    # t_f_original - t_now = 2 s < min_time_to_go -> t_go is floored at 8 s
    result = replanner.replan(r, v, m, 40.0)
    assert result["t_go"] == pytest.approx(8.0)


def test_replan_fallback_keeps_previous_reference(monkeypatch):
    """Failed replan keeps the previous trajectory (fallback path)."""
    vehicle, environment, guidance = _configs()
    replanner = GuidanceReplanner(ReplanConfig(t_f_original=42.0),
                                  vehicle, environment, guidance)

    r = np.array([800.0, 0.0, -200.0])
    v = np.array([-40.0, 0.0, -5.0])
    m = 18000.0

    first = replanner.replan(r, v, m, 0.0)
    assert first["success"] is True
    previous = first["trajectory"]

    monkeypatch.setattr(
        "rlv_gnc.guidance.replanner.solve_lcvx_3dof", _failing_solve
    )

    second = replanner.replan(r, v, m, 5.0)
    assert second["success"] is False
    assert second["trajectory"] is previous
    assert replanner.solve_count == 1


def test_replan_timeout_falls_back(monkeypatch):
    """Solver exceeding the time limit falls back to the previous reference."""
    vehicle, environment, guidance = _configs()
    replanner = GuidanceReplanner(ReplanConfig(t_f_original=42.0,
                                               solver_time_limit=1.0),
                                  vehicle, environment, guidance)

    r = np.array([800.0, 0.0, -200.0])
    v = np.array([-40.0, 0.0, -5.0])
    m = 18000.0

    first = replanner.replan(r, v, m, 0.0)
    assert first["success"] is True
    previous = first["trajectory"]

    def _slow_solve(*args, **kwargs):
        import time as _time
        _time.sleep(1.5)  # Exceeds the 1.0 s solver time limit
        return {"success": True, "status": "optimal", "solve_time": 1.5}

    monkeypatch.setattr(
        "rlv_gnc.guidance.replanner.solve_lcvx_3dof", _slow_solve
    )

    second = replanner.replan(r, v, m, 5.0)
    assert second["success"] is False
    assert second["timed_out"] is True
    assert second["trajectory"] is previous


def test_replan_failure_without_previous_returns_none(monkeypatch):
    """First replan failing returns success False and no trajectory."""
    vehicle, environment, guidance = _configs()
    replanner = GuidanceReplanner(ReplanConfig(t_f_original=42.0),
                                  vehicle, environment, guidance)

    monkeypatch.setattr(
        "rlv_gnc.guidance.replanner.solve_lcvx_3dof", _failing_solve
    )

    result = replanner.replan(
        np.array([1000.0, 0.0, 0.0]),
        np.array([-50.0, 0.0, 0.0]),
        20000.0,
        0.0,
    )
    assert result["success"] is False
    assert result["trajectory"] is None
    assert replanner.current_trajectory is None
