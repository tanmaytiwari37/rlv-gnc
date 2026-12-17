"""
Test cascade controller uses actual mass (nav_state[IDX_MASS]) not reference mass.

When actual mass is 10% lower than reference mass, the commanded thrust must equal
(actual mass) * (g + correction), not (ref mass) * (...).
"""
import numpy as np
from rlv_gnc.control.cascade import CascadeController, CascadeConfig
from rlv_gnc.core.config import (
    VehicleConfig, EnvironmentConfig, SensorConfig,
    GuidanceConfig, ControlConfig, SimConfig, Config
)
from rlv_gnc.guidance.trajectory import Trajectory, TrajectoryPoint
from rlv_gnc.core.quaternion import quat_between_vectors


def make_config():
    """Create standard config for testing."""
    return Config(
        vehicle=VehicleConfig(
            mass_wet=20000.0,
            mass_dry=5000.0,
            Isp=282.0,
            thrust_max=1_000_000.0,
            thrust_min=0.0,
            gimbal_max_deg=15.0,
            gimbal_rate_max_deg_s=20.0,
            gimbal_tau=0.05,
            engine_offset=(-10.0, 0.0, 0.0),
            inertia_wet=(50000.0, 2_000_000.0, 2_000_000.0),
            inertia_dry=(10000.0, 500_000.0, 500_000.0),
            S_ref=10.0,
            C_A=(0.5, 1.2, 1.2),
            cp_offset=(2.0, 0.0, 0.0),
        ),
        environment=EnvironmentConfig(g=9.81, rho0=1.225, H_scale=8500.0),
        sensors=SensorConfig(),
        guidance=GuidanceConfig(),
        control=ControlConfig(control_rate=50.0),
        sim=SimConfig(dt_plant=0.002, dt_control=0.02),
    )


def make_hover_reference():
    """Create a simple hover reference trajectory at 100m altitude."""
    time = np.array([0.0, 10.0])
    position = np.array([[100.0, 100.0], [0.0, 0.0], [0.0, 0.0]])  # 100m altitude
    velocity = np.zeros((3, 2))
    mass = np.array([20000.0, 20000.0])  # Reference mass = 20,000 kg
    thrust = np.array([196200.0, 196200.0])  # mg = 20000 * 9.81
    gimbal = np.zeros((3, 2))
    q = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (2, 1)).T  # Upright
    omega = np.zeros((3, 2))

    return Trajectory(time, position, velocity, q, omega, thrust, gimbal, mass)


def test_thrust_uses_actual_mass():
    """
    Test that thrust command uses actual vehicle mass, not reference mass.

    Setup: Hover reference at 100m with ref mass = 20,000 kg.
    Actual vehicle mass = 18,000 kg (10% lower).
    Position error = 0, velocity error = 0 (perfect tracking).

    In hover, thrust_accel_ref = g, a_cmd_correction = 0.
    Thrust magnitude should be actual_mass * g = 18,000 * 9.81 = 176,580 N
    NOT ref_mass * g = 20,000 * 9.81 = 196,200 N.
    """
    cfg = make_config()
    cascade_cfg = CascadeConfig(
        omega_outer=0.2,
        omega_inner=0.7, zeta_inner=0.8,
        control_rate=50.0,
    )
    ctrl = CascadeController(cascade_cfg, cfg.vehicle, cfg.control, cfg.sim)
    ctrl.set_reference_trajectory(make_hover_reference())

    # Navigation state: actual mass = 18,000 kg (10% less than ref)
    # Perfect tracking: pos=ref, vel=ref, upright, zero omega
    # State: [r_I(3), v_I(3), q_IB(4), omega_B(3), mass(1)] = 14 elements
    nav_state = np.zeros(14)
    nav_state[0] = 100.0      # altitude (UEN x = up)
    nav_state[1] = 0.0        # crossrange
    nav_state[2] = 0.0        # downrange
    nav_state[3] = 0.0        # v_up
    nav_state[4] = 0.0        # v_cross
    nav_state[5] = 0.0        # v_down
    nav_state[6] = 1.0        # q_w
    nav_state[7] = 0.0        # q_x
    nav_state[8] = 0.0        # q_y
    nav_state[9] = 0.0        # q_z
    nav_state[10] = 0.0       # omega_x
    nav_state[11] = 0.0       # omega_y
    nav_state[12] = 0.0       # omega_z
    nav_state[13] = 18000.0   # mass = 18,000 kg (10% lower than ref 20,000)

    thrust_cmd, gimbal_cmd = ctrl.compute_control(nav_state, 0.0, nav_state)

    # Convert thrust_cmd [0,1] to actual thrust
    thrust_mag = cfg.vehicle.thrust_min + thrust_cmd * (cfg.vehicle.thrust_max - cfg.vehicle.thrust_min)

    expected_thrust = 18000.0 * 9.81  # actual mass * g
    print(f"Commanded thrust: {thrust_mag:.1f} N")
    print(f"Expected (actual mass * g): {expected_thrust:.1f} N")
    print(f"Reference mass * g: {20000.0 * 9.81:.1f} N")

    # Thrust should match actual mass * g, not reference mass * g
    assert abs(thrust_mag - expected_thrust) < 10.0, \
        f"Thrust {thrust_mag:.1f} N != actual_mass*g {expected_thrust:.1f} N (diff={abs(thrust_mag-expected_thrust):.1f})"

    # Verify it does NOT match reference mass
    ref_thrust = 20000.0 * 9.81
    assert abs(thrust_mag - ref_thrust) > 100.0, \
        f"Thrust incorrectly matches reference mass: {thrust_mag:.1f} N ≈ {ref_thrust:.1f} N"

    print("Test PASSED: Thrust uses actual mass")


def test_thrust_correction_uses_actual_mass():
    """
    Test that acceleration correction converts to force using actual mass.

    Setup: Position error of 10m up, ref mass = 20,000 kg, actual mass = 18,000 kg.
    With omega_outer=0.2 and omega_v=0.2 (to match old single-gain behavior):
    Kp_vert = 3 * 0.2^2 = 0.12
    pos_err = 10m -> a_corr = -0.12 * 10 = -1.2 m/s^2
    Desired thrust = actual_mass * (g + a_corr) = 18000 * (9.81 - 1.2) = 154,980 N
    NOT ref_mass * (g + a_corr) = 20000 * 8.61 = 172,200 N.
    """
    cfg = make_config()
    cascade_cfg = CascadeConfig(
        omega_outer=0.2,
        omega_v=0.2,  # Match omega_outer for this test (old single-gain behavior)
        omega_inner=0.7, zeta_inner=0.8,
        control_rate=50.0,
    )
    ctrl = CascadeController(cascade_cfg, cfg.vehicle, cfg.control, cfg.sim)
    ctrl.set_reference_trajectory(make_hover_reference())

    # Navigation state: actual mass = 18,000 kg, 10m above reference
    nav_state = np.zeros(14)
    nav_state[0] = 110.0      # altitude = 110m (ref is 100m) -> 10m error
    nav_state[1] = 0.0
    nav_state[2] = 0.0
    nav_state[3] = 0.0
    nav_state[4] = 0.0
    nav_state[5] = 0.0
    nav_state[6] = 1.0
    nav_state[7] = 0.0
    nav_state[8] = 0.0
    nav_state[9] = 0.0
    nav_state[10] = 0.0
    nav_state[11] = 0.0
    nav_state[12] = 0.0
    nav_state[13] = 18000.0   # mass = 18,000 kg

    thrust_cmd, gimbal_cmd = ctrl.compute_control(nav_state, 0.0, nav_state)
    thrust_mag = cfg.vehicle.thrust_min + thrust_cmd * (cfg.vehicle.thrust_max - cfg.vehicle.thrust_min)

    # Kp_outer = 3 * 0.2^2 = 0.12
    # pos_err = 10m -> a_corr = -0.12 * 10 = -1.2 m/s^2
    a_corr = -0.12 * 10.0
    expected_thrust = 18000.0 * (9.81 + a_corr)  # actual_mass * (g + a_corr)
    ref_thrust = 20000.0 * (9.81 + a_corr)       # ref_mass * (g + a_corr)

    print(f"Commanded thrust: {thrust_mag:.1f} N")
    print(f"Expected (actual mass * (g+a_corr)): {expected_thrust:.1f} N")
    print(f"Reference mass * (g+a_corr): {ref_thrust:.1f} N")

    assert abs(thrust_mag - expected_thrust) < 50.0, \
        f"Thrust {thrust_mag:.1f} N != expected {expected_thrust:.1f} N"

    print("Test PASSED: Correction uses actual mass")


if __name__ == "__main__":
    test_thrust_uses_actual_mass()
    test_thrust_correction_uses_actual_mass()
    print("\nAll cascade mass tests PASSED")