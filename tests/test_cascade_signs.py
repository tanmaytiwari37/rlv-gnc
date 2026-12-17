"""
End-to-end sign and gain tests for CascadeController.

Unlike the previous version, these tests do NOT hand-code the gimbal->torque
mapping. Every sign check sends the controller's gimbal command through the
REAL plant (rigid_body_ode) and checks that the resulting angular acceleration
moves the vehicle the right way.

Conventions (from rigid_body_6dof.py):
    UEN inertial frame: x Up, y East, z North.  Body x = nose.  q = q_I<-B.
    Thrust in body: T_B = [T, T*g0, T*g1]  (g0 = gimbal_cmd[0], g1 = gimbal_cmd[1])
    Engine at r_T = [-l, 0, 0]  ->  M = r_T x T_B = [0, +l*T*g1, -l*T*g0]
    Positive rotation about +y moves the nose toward -z (North -> South).
    Positive rotation about +z moves the nose toward +y (East).

Run: uv run pytest tests/test_cascade_signs.py -v
"""
from pathlib import Path

import numpy as np

from rlv_gnc.control.cascade import CascadeConfig, CascadeController
from rlv_gnc.core.config import load_config
from rlv_gnc.dynamics.rigid_body_6dof import (
    IDX_MASS,
    IDX_OMEGA,
    IDX_POS,
    IDX_QUAT,
    IDX_VEL,
    compute_inertia,
    rigid_body_ode,
)
from rlv_gnc.guidance.trajectory import Trajectory

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "vehicle.yaml"
MASS = 18000.0          # representative mass during the landing burn [kg]


# ----------------------------------------------------------------------------- helpers
def make_controller(cascade_cfg: CascadeConfig | None = None):
    """Controller with a hover reference at the origin (upright, T = m*g)."""
    cfg = load_config(CONFIG)
    v, env = cfg.vehicle, cfg.environment
    if cascade_cfg is None:
        cascade_cfg = CascadeConfig()           # whatever the defaults are = what users get
    ctrl = CascadeController(cascade_cfg, v, cfg.control, cfg.sim)
    T_hover = MASS * env.g
    ref = Trajectory(
        time=np.array([0.0, 10.0]),
        position=np.zeros((3, 2)),
        velocity=np.zeros((3, 2)),
        quaternion=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)).T,
        omega=np.zeros((3, 2)),
        thrust=np.array([T_hover, T_hover]),
        gimbal=np.zeros((3, 2)),
        mass=np.array([MASS, MASS]),
    )
    ctrl.set_reference_trajectory(ref)
    return ctrl, cfg, T_hover


def state(pos=(0, 0, 0), vel=(0, 0, 0), q=(1, 0, 0, 0), omega=(0, 0, 0)):
    x = np.zeros(14)
    x[IDX_POS], x[IDX_VEL], x[IDX_QUAT], x[IDX_OMEGA] = pos, vel, q, omega
    x[IDX_MASS] = MASS
    return x


def plant_omega_dot(x, gimbal_cmd, cfg, T):
    """Angular acceleration the REAL plant produces for this gimbal (no drag, no lag)."""
    xdot = rigid_body_ode(x, np.zeros(4), 0.0, cfg.vehicle, cfg.environment,
                          0.0, np.zeros(3), T, np.asarray(gimbal_cmd, dtype=float))
    return xdot[IDX_OMEGA]


def rot_y(deg):   # quaternion for a rotation about body/inertial +y
    a = np.radians(deg) / 2
    return np.array([np.cos(a), 0.0, np.sin(a), 0.0])


def rot_z(deg):
    a = np.radians(deg) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


# ----------------------------------------------------------------------------- plant
def test_plant_torque_mapping():
    """The plant itself: g1 -> +My, g0 -> -Mz (this is the ground truth for all other tests)."""
    _, cfg, T = make_controller()
    x = state()
    I = compute_inertia(MASS, cfg.vehicle.mass_wet, cfg.vehicle.mass_dry,
                        np.array(cfg.vehicle.inertia_wet), np.array(cfg.vehicle.inertia_dry))
    l = -cfg.vehicle.engine_offset[0]
    wd = plant_omega_dot(x, [0.01, 0.02, 0.0], cfg, T)
    assert np.isclose(wd[1], +l * T * 0.02 / I[1], rtol=1e-9), f"My mapping wrong: {wd}"
    assert np.isclose(wd[2], -l * T * 0.01 / I[2], rtol=1e-9), f"Mz mapping wrong: {wd}"
    assert abs(wd[0]) < 1e-12, f"gimbal must not create roll: {wd}"


# ----------------------------------------------------------------------------- inner loop, end to end
def test_pitch_error_restores():
    """Nose 2 deg toward +z (rotation -2 deg about y) -> plant must accelerate about +y."""
    ctrl, cfg, T = make_controller()
    x = state(q=rot_y(-2.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    wd = plant_omega_dot(x, g, cfg, T)
    assert wd[1] > 0, f"pitch error not corrected: gimbal={np.degrees(g)} deg, omega_dot={wd}"
    assert abs(wd[2]) < 1e-3 * abs(wd[1]), f"pitch error leaked into yaw: {wd}"


def test_yaw_error_restores():
    """Nose 2 deg toward +y (rotation +2 deg about z) -> plant must accelerate about -z."""
    ctrl, cfg, T = make_controller()
    x = state(q=rot_z(+2.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    wd = plant_omega_dot(x, g, cfg, T)
    assert wd[2] < 0, f"yaw error not corrected: gimbal={np.degrees(g)} deg, omega_dot={wd}"
    assert abs(wd[1]) < 1e-3 * abs(wd[2]), f"yaw error leaked into pitch: {wd}"


def test_pitch_rate_is_damped():
    """Upright, pitching at +0.05 rad/s -> plant must decelerate it (omega_dot_y < 0)."""
    ctrl, cfg, T = make_controller()
    x = state(omega=(0.0, 0.05, 0.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    wd = plant_omega_dot(x, g, cfg, T)
    assert wd[1] < 0, f"NEGATIVE DAMPING in pitch: gimbal={np.degrees(g)} deg, omega_dot={wd}"


def test_yaw_rate_is_damped():
    ctrl, cfg, T = make_controller()
    x = state(omega=(0.0, 0.0, 0.05))
    _, g = ctrl.compute_control(x, 0.0, x)
    wd = plant_omega_dot(x, g, cfg, T)
    assert wd[2] < 0, f"NEGATIVE DAMPING in yaw: gimbal={np.degrees(g)} deg, omega_dot={wd}"


def test_quat_sign_flip():
    """q and -q are the same attitude -> no correction."""
    ctrl, cfg, T = make_controller()
    x = state(q=(-1.0, 0.0, 0.0, 0.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    assert np.all(np.abs(g[:2]) < 1e-6), f"double-cover not handled: gimbal={np.degrees(g)} deg"


# ----------------------------------------------------------------------------- outer loop, end to end
def test_north_position_error_turns_nose_south():
    """+1 m North of the reference -> must start rotating nose toward -z (omega_dot_y > 0)."""
    ctrl, cfg, T = make_controller()
    x = state(pos=(0.0, 0.0, 1.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    wd = plant_omega_dot(x, g, cfg, T)
    assert wd[1] > 0, f"wrong direction for +z position error: gimbal={np.degrees(g)} deg, omega_dot={wd}"


def test_north_velocity_error_turns_nose_south():
    ctrl, cfg, T = make_controller()
    x = state(vel=(0.0, 0.0, 1.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    wd = plant_omega_dot(x, g, cfg, T)
    assert wd[1] > 0, f"wrong direction for +z velocity error: gimbal={np.degrees(g)} deg, omega_dot={wd}"


def test_east_position_error_turns_nose_west():
    """+1 m East -> nose toward -y (omega_dot_z < 0). FAILS while cascade.py zeroes the crossrange correction."""
    ctrl, cfg, T = make_controller()
    x = state(pos=(0.0, 1.0, 0.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    wd = plant_omega_dot(x, g, cfg, T)
    assert wd[2] < 0, f"no/wrong crossrange correction: gimbal={np.degrees(g)} deg, omega_dot={wd}"


# ----------------------------------------------------------------------------- gain sanity
def test_inner_loop_gains_are_physically_sane():
    """
    Effective inner-loop natural frequency must fit the actuator.
    For a 1 deg pitch error at rest, gimbal = Kp_eff * 1 deg, and
        omega_n = sqrt(l*T/J * Kp_eff).
    Design target ~0.7 rad/s. Above ~1.2 rad/s the 15 deg / 20 deg/s gimbal saturates
    and the loop tumbles (planar sim: Kp=20, Kd=5 -> tilt > 300 deg).
    """
    ctrl, cfg, T = make_controller()
    x = state(q=rot_y(-1.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    Kp_eff = abs(g[1]) / np.radians(1.0)
    I = compute_inertia(MASS, cfg.vehicle.mass_wet, cfg.vehicle.mass_dry,
                        np.array(cfg.vehicle.inertia_wet), np.array(cfg.vehicle.inertia_dry))
    l = -cfg.vehicle.engine_offset[0]
    wn = np.sqrt(l * T / I[1] * Kp_eff)
    assert 0.4 <= wn <= 1.2, (f"inner loop omega_n = {wn:.2f} rad/s (Kp_eff = {Kp_eff:.2f}); "
                              f"must be 0.4-1.2 rad/s. Compute Kp = wn^2*J/(l*T), Kd = 2*zeta*wn*J/(l*T).")


def test_small_error_does_not_saturate_gimbal():
    """A 5 deg attitude error must need well under the 15 deg gimbal limit."""
    ctrl, cfg, T = make_controller()
    x = state(q=rot_y(-5.0))
    _, g = ctrl.compute_control(x, 0.0, x)
    g_max = np.radians(cfg.vehicle.gimbal_max_deg)
    assert abs(g[1]) < 0.6 * g_max, (f"5 deg error already needs {np.degrees(abs(g[1])):.1f} deg of gimbal "
                                     f"(limit {cfg.vehicle.gimbal_max_deg} deg): inner-loop gain too high")
