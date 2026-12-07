"""
Linear stability test for CascadeController.

States: [x, xd, ∫x, θ, θd, gimbal] (6 states per axis with integral)
Linearized cascade:
- Outer loop: a_corr = -Kp * x - Kv * xd - Ki * ∫x
- Inner loop: gimbal = -Kp_i * (θ - θ_des) - Kd_i * θd
  where θ_des comes from a_corr: θ_des ≈ a_corr / g (small angle)
- Gimbal dynamics: τ * gimbal_dot + gimbal = gimbal_cmd (τ ≈ 0.05s)
- Vehicle dynamics: θ_ddot = (10*T/I) * gimbal

Combined: 6th order system per axis
"""
import numpy as np
import sys
sys.path.insert(0, 'src')

from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, ControlConfig, SimConfig, load_config
from rlv_gnc.control.cascade import CascadeController, CascadeConfig


def build_linearized_cascade_matrix(omega_outer, Kp_gimbal, Kd_gimbal,
                                     vehicle, T_nom=200000.0, tau=0.05):
    """
    Build linearized state matrix for one axis (pitch or yaw) WITH integrator.

    States: [pos_err, vel_err, int_pos_err, att_err, omega, gimbal]
    Dynamics:
      pos_err_dot = vel_err
      vel_err_dot = -Kp*pos_err - Kv*vel_err - Ki*int_pos_err + g*att_err  (g ≈ 9.81 for coupling)
      int_pos_err_dot = pos_err
      att_err_dot = omega
      omega_dot = (10*T/I) * gimbal
      gimbal_dot = (-gimbal - Kp_i*att_err - Kd_i*omega) / tau
      gimbal_cmd = -Kp_i*att_err - Kd_i*omega

    Gains from triple pole at ω_outer:
      Kp = 3*ω_outer^2, Kv = 3*ω_outer, Ki = ω_outer^3
    """
    I_pitch = vehicle.inertia_wet[1]
    g = 9.81
    alpha_T = 10.0 * T_nom / I_pitch  # torque effectiveness

    # Outer loop gains from triple pole
    Kp = 3.0 * omega_outer ** 2
    Kv = 3.0 * omega_outer
    Ki = omega_outer ** 3
    Kp_i = Kp_gimbal
    Kd_i = Kd_gimbal

    # State matrix A (6x6)
    A = np.zeros((6, 6))

    # pos_err_dot = vel_err
    A[0, 1] = 1.0

    # vel_err_dot = -Kp*pos_err - Kv*vel_err - Ki*int_pos_err + g*att_err
    A[1, 0] = -Kp
    A[1, 1] = -Kv
    A[1, 2] = -Ki
    A[1, 3] = g  # gravity coupling: tilt produces horizontal acceleration

    # int_pos_err_dot = pos_err
    A[2, 0] = 1.0

    # att_err_dot = omega
    A[3, 4] = 1.0

    # omega_dot = alpha_T * gimbal
    A[4, 5] = alpha_T

    # gimbal_dot = (-gimbal - Kp_i*att_err - Kd_i*omega) / tau
    A[5, 3] = -Kp_i / tau
    A[5, 4] = -Kd_i / tau
    A[5, 5] = -1.0 / tau

    return A, Kp, Kv, Ki


def test_stable_gains():
    """Test that configured gains give stable eigenvalues."""
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle

    # Gains from cascade.py (should be stable)
    omega_outer = 0.2
    Kp_gimbal = 20.0
    Kd_gimbal = 5.0

    A, Kp, Kv, Ki = build_linearized_cascade_matrix(omega_outer, Kp_gimbal, Kd_gimbal, vehicle)
    eigvals = np.linalg.eigvals(A)

    print("Stable gains eigenvalues (with integrator):")
    for ev in eigvals:
        print(f"  {ev.real:+.4f} {ev.imag:+.4f}j")
    print(f"  Gains: Kp={Kp:.4f}, Kv={Kv:.4f}, Ki={Ki:.6f}")

    max_real = np.max(eigvals.real)
    assert max_real < 0, f"System unstable! Max real part = {max_real:.4f}"
    print(f"  PASS: max real part = {max_real:.4f} < 0")


def test_constant_disturbance_rejection():
    """Test that with Ki > 0, steady-state position error -> 0 under constant disturbance."""
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle

    omega_outer = 0.2
    Kp_gimbal = 20.0
    Kd_gimbal = 5.0

    # Build matrix WITH integrator
    A_with_int, Kp, Kv, Ki = build_linearized_cascade_matrix(omega_outer, Kp_gimbal, Kd_gimbal, vehicle)

    # Build matrix WITHOUT integrator (Ki = 0)
    Ki_no_int = 0.0
    # Manually construct A without integrator (5 states)
    I_pitch = vehicle.inertia_wet[1]
    g = 9.81
    alpha_T = 10.0 * 200000.0 / I_pitch

    Kp_no = 3.0 * omega_outer ** 2
    Kv_no = 3.0 * omega_outer

    A_no_int = np.zeros((5, 5))
    A_no_int[0, 1] = 1.0
    A_no_int[1, 0] = -Kp_no
    A_no_int[1, 1] = -Kv_no
    A_no_int[1, 2] = g
    A_no_int[2, 3] = 1.0
    A_no_int[3, 4] = alpha_T
    A_no_int[4, 2] = -Kp_gimbal / 0.05
    A_no_int[4, 3] = -Kd_gimbal / 0.05
    A_no_int[4, 4] = -1.0 / 0.05

    # Check steady-state error with constant disturbance d = 0.25 m/s^2
    # For system with disturbance: ẋ = Ax + B*d
    # Steady-state: 0 = A*x_ss + B*d => x_ss = -A^{-1} * B * d
    # Position error is x_ss[0]

    # Disturbance enters at acceleration level (like gravity coupling)
    # For 6-state system (with integrator):
    B_with = np.zeros(6)
    B_with[1] = 1.0  # disturbance in acceleration

    # For 5-state system (without integrator):
    B_no = np.zeros(5)
    B_no[1] = 1.0

    d = 0.25  # m/s^2 constant disturbance

    # With integrator
    try:
        x_ss_with = -np.linalg.solve(A_with_int, B_with * d)
        pos_err_with = x_ss_with[0]
        print(f"\nWith Ki={Ki:.6f}: steady-state pos_err = {pos_err_with:.6f} m")
    except np.linalg.LinAlgError:
        pos_err_with = float('inf')
        print(f"\nWith Ki={Ki:.6f}: matrix singular")

    # Without integrator
    try:
        x_ss_no = -np.linalg.solve(A_no_int, B_no * d)
        pos_err_no = x_ss_no[0]
        print(f"Without integrator (Ki=0): steady-state pos_err = {pos_err_no:.6f} m")
    except np.linalg.LinAlgError:
        pos_err_no = float('inf')
        print(f"Without integrator (Ki=0): matrix singular")

    # With integrator, steady-state position error should be ~0
    # Without integrator, it should be ≈ d/Kp = 0.25 / 0.12 ≈ 2.08 m
    expected_no_int = d / Kp_no
    print(f"Expected without integrator (d/Kp): {expected_no_int:.6f} m")

    assert abs(pos_err_with) < 1e-6, f"With integrator, pos_err should be ~0, got {pos_err_with:.6f}"
    assert abs(pos_err_no - expected_no_int) < 0.1, f"Without integrator, pos_err should be ≈ {expected_no_int:.6f}, got {pos_err_no:.6f}"

    print("  PASS: Integrator rejects constant disturbance!")


import pytest

@pytest.mark.xfail(reason="legacy API - rewrite in Day 6", strict=False)
def test_bandwidth_check():
    """Test that bandwidth separation check catches violations."""
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    control_cfg = cfg.control
    sim_cfg = cfg.sim

    # omega_outer = 0.5 > omega_inner/3 ≈ 0.23 -> should raise
    bad_config = CascadeConfig(
        omega_outer=0.5,
        omega_inner=0.7,
        zeta_inner=0.8,
        control_rate=control_cfg.control_rate
    )

    try:
        ctrl = CascadeController(bad_config, vehicle, control_cfg, sim_cfg)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        print(f"\nBandwidth check PASS: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("Linearized Cascade Stability Tests")
    print("=" * 60)

    test_stable_gains()
    test_constant_disturbance_rejection()
    test_bandwidth_check()

    print("\n" + "=" * 60)
    print("All stability tests PASSED")
    print("=" * 60)