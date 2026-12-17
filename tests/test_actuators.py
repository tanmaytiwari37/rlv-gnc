"""
Test gimbal actuator dynamics.

Steps the real ActuatorModel at dt=0.002, tau=0.05, 20 deg/s, limit 15 deg.
"""
import numpy as np

from rlv_gnc.core.config import (
    Config,
    ControlConfig,
    EnvironmentConfig,
    GuidanceConfig,
    SensorConfig,
    SimConfig,
    VehicleConfig,
)
from rlv_gnc.dynamics.actuators import create_actuators


def make_actuator():
    """Create actuator with standard config: tau=0.05, rate_max=20 deg/s, limit=15 deg."""
    # Build a minimal config with required fields
    config = Config(
        vehicle=VehicleConfig(
            gimbal_max_deg=15.0,
            gimbal_rate_max_deg_s=20.0,
            gimbal_tau=0.05,
            thrust_max=1e6,
            thrust_min=0.0,
        ),
        environment=EnvironmentConfig(),
        sensors=SensorConfig(),
        guidance=GuidanceConfig(),
        control=ControlConfig(),
        sim=SimConfig(),
    )
    return create_actuators(config.vehicle)


def test_gimbal_10deg_step():
    """10 deg step from 0: at t=0.25 s gimbal = 5.0 ± 0.3 deg; at t=0.6 s > 9.8 deg."""
    act = make_actuator()
    act.reset(thrust_init=1e5, gimbal_init=np.zeros(3))

    dt = 0.002
    cmd = np.array([0.0, np.radians(10.0), 0.0])

    # Step for 0.25 s (125 steps)
    for _ in range(int(0.25 / dt)):
        act.step(0.1, cmd, dt)

    gim_deg = np.degrees(act.get_gimbal())
    print(f"t=0.25s: gimbal = {gim_deg[1]:.3f} deg (expected 5.0 ± 0.3)")
    assert 4.7 <= gim_deg[1] <= 5.3, f"t=0.25s: got {gim_deg[1]:.3f}, expected 5.0 ± 0.3"

    # Step for 0.6 s (300 steps)
    for _ in range(int(0.6 / dt) - int(0.25 / dt)):
        act.step(0.1, cmd, dt)

    gim_deg = np.degrees(act.get_gimbal())
    print(f"t=0.6s: gimbal = {gim_deg[1]:.3f} deg (expected > 9.8)")
    assert gim_deg[1] > 9.8, f"t=0.6s: got {gim_deg[1]:.3f}, expected > 9.8"


def test_gimbal_0_5deg_step():
    """0.5 deg step: at t=0.05 s gimbal = 0.5*(1-e^-1) ± 0.03 deg (first-order lag)."""
    act = make_actuator()
    act.reset(thrust_init=1e5, gimbal_init=np.zeros(3))

    dt = 0.002
    cmd = np.array([0.0, np.radians(0.5), 0.0])

    # Step for 0.05 s (25 steps)
    for _ in range(int(0.05 / dt)):
        act.step(0.1, cmd, dt)

    gim_deg = np.degrees(act.get_gimbal())
    expected = 0.5 * (1 - np.exp(-1))  # ~0.316 deg
    print(f"t=0.05s: gimbal = {gim_deg[1]:.3f} deg (expected {expected:.3f} ± 0.03)")
    assert abs(gim_deg[1] - expected) < 0.03, f"t=0.05s: got {gim_deg[1]:.3f}, expected {expected:.3f} ± 0.03"


def test_gimbal_30deg_saturates():
    """30 deg command saturates at exactly 15 deg."""
    act = make_actuator()
    act.reset(thrust_init=1e5, gimbal_init=np.zeros(3))

    dt = 0.002
    cmd = np.array([0.0, np.radians(30.0), 0.0])

    # Step long enough to saturate
    for _ in range(int(2.0 / dt)):
        act.step(0.1, cmd, dt)

    gim_deg = np.degrees(act.get_gimbal())
    print(f"t=2.0s: gimbal = {gim_deg[1]:.3f} deg (expected 15.0)")
    assert abs(gim_deg[1] - 15.0) < 1e-6, f"Expected 15.0 deg, got {gim_deg[1]:.3f}"


if __name__ == "__main__":
    test_gimbal_10deg_step()
    test_gimbal_0_5deg_step()
    test_gimbal_30deg_saturates()
    print("All actuator tests PASSED")