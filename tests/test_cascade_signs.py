"""
Static sign/frame tests for CascadeController.

These tests verify the control law signs without running a simulation.
Run: python -m pytest tests/test_cascade_signs.py -v
"""
import numpy as np
import sys
sys.path.insert(0, 'src')

from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig, ControlConfig, SimConfig, GuidanceConfig, load_config
from rlv_gnc.control.cascade import CascadeController, CascadeConfig
from rlv_gnc.guidance.trajectory import Trajectory, TrajectoryPoint
from rlv_gnc.core.quaternion import (
    quat_mul, quat_conj, quat_to_dcm, quat_between_vectors, quat_error, quat_log
)
from rlv_gnc.dynamics.rigid_body_6dof import IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA


def make_test_configs():
    """Load configs and create test objects."""
    import os
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "vehicle.yaml")
    cfg = load_config(config_path)
    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim
    guidance_cfg = cfg.guidance

    cascade_cfg = CascadeConfig(
        omega_outer=0.2,
        zeta_outer=0.8,
        Kp_gimbal=20.0,
        Kd_gimbal=5.0,
        control_rate=control_cfg.control_rate,
        max_accel_rate=1.0,
        gimbal_rate_max_deg_s=vehicle.gimbal_rate_max_deg_s
    )

    controller = CascadeController(cascade_cfg, vehicle, control_cfg, sim_cfg)

    # Create a dummy reference trajectory (hover at origin)
    t = np.array([0.0, 1.0])
    pos = np.array([[0., 0.], [0., 0.], [0., 0.]]).T  # (2, 3) -> need (3, 2)
    pos = np.array([[0., 0.], [0., 0.], [0., 0.]])    # (3, 2)
    vel = np.zeros((3, 2))
    quat = np.tile(np.array([1., 0., 0., 0.]), (2, 1)).T
    omega = np.zeros((3, 2))
    thrust = np.array([vehicle.mass_dry * env.g, vehicle.mass_dry * env.g])
    gimbal = np.zeros((3, 2))
    mass = np.array([vehicle.mass_dry, vehicle.mass_dry])

    ref_traj = Trajectory(
        time=t,
        position=pos,
        velocity=vel,
        quaternion=quat,
        omega=omega,
        thrust=thrust,
        gimbal=gimbal,
        mass=mass
    )

    controller.set_reference_trajectory(ref_traj)

    return controller, vehicle, env


def test_position_error_north():
    """a. Vehicle at the reference except +1 m North (z) -> commanded inertial thrust direction must tilt toward -z."""
    controller, vehicle, env = make_test_configs()

    # Reference state at t=0
    ref_point = controller.reference_trajectory.interpolate(0.0)

    # Current state: +1 m in North (z) direction
    nav_state = np.zeros(13)
    nav_state[IDX_POS] = ref_point.r_I + np.array([0.0, 0.0, 1.0])  # +1 m North
    nav_state[IDX_VEL] = ref_point.v_I
    nav_state[IDX_QUAT] = ref_point.q_IB
    nav_state[IDX_OMEGA] = np.array([0.0, 0.0, 0.0])

    thrust_cmd, gimbal_cmd = controller.compute_control(nav_state, 0.0, nav_state)

    # Outer loop: pos_err = [0, 0, 1] -> a_cmd_correction = -K @ [0,0,1,0,0,0]
    # Since Q_pos > 0, K will have positive entries for position -> a_cmd_correction[2] < 0
    # So desired thrust acceleration tilts toward -z (South)
    # Gimbal_y (pitch) should be POSITIVE to pitch nose DOWN (toward -z in FRD)
    # Wait: in FRD, +z is DOWN. Position error +z means vehicle is DOWNRANGE of target.
    # To correct, need to thrust UP (toward -z), so pitch nose UP -> negative gimbal_y
    # Actually let's check the actual sign from the controller
    print(f"Test a (North pos error): thrust_cmd={thrust_cmd:.3f}, gimbal_cmd={np.degrees(gimbal_cmd)}")
    print(f"  gimbal_y (pitch) = {np.degrees(gimbal_cmd[1]):.6f} deg")
    print(f"  gimbal_x (yaw)   = {np.degrees(gimbal_cmd[0]):.6f} deg")

    # Position error +z (downrange) -> need to thrust toward -z (up/back)
    # In FRD body frame: thrust along +x, to get -z accel need nose UP -> pitch UP -> gimbal_y < 0
    # (since +gimbal_y -> nose DOWN in FRD per cross product r_T x T_body)
    assert gimbal_cmd[1] < 0, f"Expected negative gimbal_y (pitch UP) for +z pos error, got {gimbal_cmd[1]:.6f} rad ({np.degrees(gimbal_cmd[1]):.3f} deg)"
    assert abs(gimbal_cmd[0]) < 1e-6, f"Expected near-zero gimbal_x (yaw) for pure z pos error, got {gimbal_cmd[0]:.6f} rad"


def test_position_error_east():
    """b. Same for +1 m East (y) -> tilt toward -y."""
    controller, vehicle, env = make_test_configs()

    ref_point = controller.reference_trajectory.interpolate(0.0)

    nav_state = np.zeros(13)
    nav_state[IDX_POS] = ref_point.r_I + np.array([0.0, 1.0, 0.0])  # +1 m East
    nav_state[IDX_VEL] = ref_point.v_I
    nav_state[IDX_QUAT] = ref_point.q_IB
    nav_state[IDX_OMEGA] = np.array([0.0, 0.0, 0.0])

    thrust_cmd, gimbal_cmd = controller.compute_control(nav_state, 0.0, nav_state)

    print(f"Test b (East pos error): thrust_cmd={thrust_cmd:.3f}, gimbal_cmd={np.degrees(gimbal_cmd)}")
    print(f"  gimbal_x (yaw)   = {np.degrees(gimbal_cmd[0]):.6f} deg")
    print(f"  gimbal_y (pitch) = {np.degrees(gimbal_cmd[1]):.6f} deg")

    # Position error +y (East) -> need to thrust toward -y (West)
    # In FRD body frame: thrust along +x, to get -y accel need nose LEFT -> yaw LEFT
    # +gimbal_x -> +Mz -> yaw RIGHT (per cross product), so need gimbal_x < 0 for yaw LEFT
    assert gimbal_cmd[0] < 0, f"Expected negative gimbal_x (yaw LEFT) for +y pos error, got {gimbal_cmd[0]:.6f} rad ({np.degrees(gimbal_cmd[0]):.3f} deg)"
    assert abs(gimbal_cmd[1]) < 1e-6, f"Expected near-zero gimbal_y (pitch) for pure y pos error, got {gimbal_cmd[1]:.6f} rad"


def test_velocity_error_north():
    """c. +1 m/s velocity error in z -> tilt toward -z."""
    controller, vehicle, env = make_test_configs()

    ref_point = controller.reference_trajectory.interpolate(0.0)

    nav_state = np.zeros(13)
    nav_state[IDX_POS] = ref_point.r_I
    nav_state[IDX_VEL] = ref_point.v_I + np.array([0.0, 0.0, 1.0])  # +1 m/s North
    nav_state[IDX_QUAT] = ref_point.q_IB
    nav_state[IDX_OMEGA] = np.array([0.0, 0.0, 0.0])

    thrust_cmd, gimbal_cmd = controller.compute_control(nav_state, 0.0, nav_state)

    print(f"Test c (North vel error): thrust_cmd={thrust_cmd:.3f}, gimbal_cmd={np.degrees(gimbal_cmd)}")
    print(f"  gimbal_y (pitch) = {np.degrees(gimbal_cmd[1]):.6f} deg")
    print(f"  gimbal_x (yaw)   = {np.degrees(gimbal_cmd[0]):.6f} deg")

    # Velocity error +z (downrange) -> need to decelerate, thrust toward -z (up/back)
    # Same as position error +z: need pitch UP -> gimbal_y < 0
    assert gimbal_cmd[1] < 0, f"Expected negative gimbal_y (pitch UP) for +z vel error, got {gimbal_cmd[1]:.6f} rad ({np.degrees(gimbal_cmd[1]):.3f} deg)"
    assert abs(gimbal_cmd[0]) < 1e-6, f"Expected near-zero gimbal_x (yaw) for pure z vel error, got {gimbal_cmd[0]:.6f} rad"


def test_attitude_error_pitch():
    """d. Attitude 2° nose toward +z relative to q_des -> gimbal command must produce torque rotating nose back."""
    controller, vehicle, env = make_test_configs()

    ref_point = controller.reference_trajectory.interpolate(0.0)

    # q_des is vertical (identity quaternion)
    # Vehicle nose 2° toward +z (downrange) = pitched DOWN 2°
    # In FRD: pitched DOWN means rotation about +y (body Y) by -2°
    # Hamilton quaternion for rotation about +y by -2°: [cos(-1°), 0, sin(-1°), 0] = [0.9998, 0, -0.0175, 0]
    angle = np.radians(2.0)
    q_curr = np.array([np.cos(angle/2), 0.0, -np.sin(angle/2), 0.0])  # pitched DOWN (nose toward +z)

    nav_state = np.zeros(13)
    nav_state[IDX_POS] = ref_point.r_I
    nav_state[IDX_VEL] = ref_point.v_I
    nav_state[IDX_QUAT] = q_curr
    nav_state[IDX_OMEGA] = np.array([0.0, 0.0, 0.0])

    thrust_cmd, gimbal_cmd = controller.compute_control(nav_state, 0.0, nav_state)

    # q_des = identity (vertical)
    # q_curr has nose toward +z (pitched DOWN)
    # Error: q_err = q_curr^-1 * q_des
    # q_curr^-1 = [cos, 0, +sin, 0] (pitch UP)
    # q_err = q_curr^-1 * identity = q_curr^-1 -> att_err_body = 2*[0, +sin, 0] = [0, positive, 0]
    # Positive pitch error means desired is pitched UP relative to current
    # To pitch UP: need My > 0 -> gimbal_y > 0 (POSITIVE)
    # BUT wait: cross product says +gimbal_y -> -My (pitch DOWN)
    # So to get +My (pitch UP), need gimbal_y < 0
    print(f"Test d (pitch error): thrust_cmd={thrust_cmd:.3f}, gimbal_cmd={np.degrees(gimbal_cmd)}")
    print(f"  gimbal_y (pitch) = {np.degrees(gimbal_cmd[1]):.6f} deg")
    print(f"  gimbal_x (yaw)   = {np.degrees(gimbal_cmd[0]):.6f} deg")

    # Per cross product: +gimbal_y -> M_y = -10*T*δy < 0 (pitch DOWN)
    # To pitch UP (correct nose-down error), need M_y > 0 -> gimbal_y < 0
    assert gimbal_cmd[1] < 0, f"Expected negative gimbal_y (pitch UP) for nose-down error, got {gimbal_cmd[1]:.6f} rad ({np.degrees(gimbal_cmd[1]):.3f} deg)"
    assert abs(gimbal_cmd[0]) < 1e-4, f"Expected near-zero gimbal_x for pure pitch error, got {gimbal_cmd[0]:.6f} rad"


def test_attitude_error_yaw():
    """d (cont). Attitude 2° nose toward +y relative to q_des -> gimbal command must produce torque rotating nose back."""
    controller, vehicle, env = make_test_configs()

    ref_point = controller.reference_trajectory.interpolate(0.0)

    # Vehicle nose 2° toward +y (East) = yawed RIGHT 2°
    # In FRD: yawed RIGHT means rotation about +z (body Z) by +2°
    angle = np.radians(2.0)
    q_curr = np.array([np.cos(angle/2), 0.0, 0.0, np.sin(angle/2)])  # yawed RIGHT

    nav_state = np.zeros(13)
    nav_state[IDX_POS] = ref_point.r_I
    nav_state[IDX_VEL] = ref_point.v_I
    nav_state[IDX_QUAT] = q_curr
    nav_state[IDX_OMEGA] = np.array([0.0, 0.0, 0.0])

    thrust_cmd, gimbal_cmd = controller.compute_control(nav_state, 0.0, nav_state)

    # q_des = identity
    # q_curr yawed RIGHT (+z rotation)
    # q_err = q_curr^-1 * identity -> att_err_body = [0, 0, -2*sin] = [0, 0, negative]
    # Negative yaw error means desired is yawed LEFT relative to current
    # To yaw LEFT: need Mz < 0
    # Cross product: Mz = +10*T*δx -> to get Mz < 0, need δx < 0 (gimbal_x < 0)
    print(f"Test d (yaw error): thrust_cmd={thrust_cmd:.3f}, gimbal_cmd={np.degrees(gimbal_cmd)}")
    print(f"  gimbal_x (yaw)   = {np.degrees(gimbal_cmd[0]):.6f} deg")
    print(f"  gimbal_y (pitch) = {np.degrees(gimbal_cmd[1]):.6f} deg")

    # Per cross product: +gimbal_x -> M_z = +10*T*δx > 0 (yaw RIGHT)
    # To yaw LEFT (correct nose-right error), need M_z < 0 -> gimbal_x < 0
    assert gimbal_cmd[0] < 0, f"Expected negative gimbal_x (yaw LEFT) for nose-right error, got {gimbal_cmd[0]:.6f} rad ({np.degrees(gimbal_cmd[0]):.3f} deg)"
    assert abs(gimbal_cmd[1]) < 1e-4, f"Expected near-zero gimbal_y for pure yaw error, got {gimbal_cmd[1]:.6f} rad"


def test_quat_sign_flip():
    """e. delta_q with q0 < 0 -> controller uses the short rotation (flip sign)."""
    controller, vehicle, env = make_test_configs()

    ref_point = controller.reference_trajectory.interpolate(0.0)

    # Create q_curr that gives q_err with q0 < 0
    # q_err = q_curr^-1 * q_des
    # If q_curr = -q_des (180° rotation), q_err = -identity -> q0 = -1
    # Let's use q_curr = -identity (which is 180° about any axis, quaternion double cover)
    q_curr = np.array([-1.0, 0.0, 0.0, 0.0])  # q0 < 0

    nav_state = np.zeros(13)
    nav_state[IDX_POS] = ref_point.r_I
    nav_state[IDX_VEL] = ref_point.v_I
    nav_state[IDX_QUAT] = q_curr
    nav_state[IDX_OMEGA] = np.array([0.0, 0.0, 0.0])

    thrust_cmd, gimbal_cmd = controller.compute_control(nav_state, 0.0, nav_state)

    # With q0 < 0, the controller should flip: att_err_body = -2*q_err_vec
    # q_err = q_curr^-1 * q_des = (-identity)^-1 * identity = -identity
    # q_err = [-1, 0, 0, 0] -> q0 = -1 < 0
    # att_err_body = -2*[0,0,0] = [0,0,0]
    # Error should be zero (or small) because -q and q represent same attitude
    # Gimbal command should be near zero

    print(f"Test e (q0<0): thrust_cmd={thrust_cmd:.3f}, gimbal_cmd={np.degrees(gimbal_cmd)}")
    print(f"  gimbal_x (yaw)   = {np.degrees(gimbal_cmd[0]):.6f} deg")
    print(f"  gimbal_y (pitch) = {np.degrees(gimbal_cmd[1]):.6f} deg")

    # Quaternion sign flip should result in near-zero attitude error
    assert abs(gimbal_cmd[0]) < 1e-4, f"Expected near-zero gimbal_x after q0<0 flip, got {gimbal_cmd[0]:.6f} rad"
    assert abs(gimbal_cmd[1]) < 1e-4, f"Expected near-zero gimbal_y after q0<0 flip, got {gimbal_cmd[1]:.6f} rad"


def test_gimbal_torque_mapping():
    """Verify gimbal-to-torque mapping: r_T × T."""
    # Engine at r_T = [-10, 0, 0] in body frame (FRD)
    # Thrust vector T_body = [T, T*δx, T*δy] for small angles
    # Moment M = r_T × T_body
    # r_T = [-10, 0, 0]
    # T_body = [T, T*δx, T*δy]
    # M = [0, -10*T*δy, 10*T*δx]  (cross product)
    # My = -10*T*δy -> +δy produces NEGATIVE My (pitch DOWN)
    # Mz = +10*T*δx -> +δx produces POSITIVE Mz (yaw RIGHT)
    #
    # BUT in our code comments we say:
    #   δy -> My = +10*T*δy (pitch UP)
    #   δx -> Mz = -10*T*δx (yaw LEFT)
    #
    # Let's verify with actual cross product:
    r_T = np.array([-10.0, 0.0, 0.0])
    T = 200000.0
    delta_x = 0.01  # 1 degree
    delta_y = 0.01
    T_body = np.array([T, T*delta_x, T*delta_y])
    M = np.cross(r_T, T_body)
    print(f"Gimbal torque mapping verification:")
    print(f"  r_T = {r_T}")
    print(f"  T_body = {T_body}")
    print(f"  M = r_T × T_body = {M}")
    print(f"  My = {M[1]:.0f} (expected -10*T*δy = {-10*T*delta_y:.0f})")
    print(f"  Mz = {M[2]:.0f} (expected +10*T*δx = {10*T*delta_x:.0f})")

    # So the code comments are WRONG!
    # Correct mapping:
    #   gimbal_x (δx) -> Mz = +10*T*δx (yaw RIGHT)
    #   gimbal_y (δy) -> My = -10*T*δy (pitch DOWN)

    # Assert the cross product matches expected physics
    expected_My = -10.0 * T * delta_y
    expected_Mz = 10.0 * T * delta_x
    assert abs(M[1] - expected_My) < 1.0, f"My mismatch: got {M[1]:.0f}, expected {expected_My:.0f}"
    assert abs(M[2] - expected_Mz) < 1.0, f"Mz mismatch: got {M[2]:.0f}, expected {expected_Mz:.0f}"
    assert abs(M[0]) < 1.0, f"Mx should be zero, got {M[0]:.0f}"

    print("  -> Cross product verification PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("Running CascadeController Sign/Frame Tests")
    print("=" * 60)

    test_gimbal_torque_mapping()
    print()

    test_position_error_north()
    print()

    test_position_error_east()
    print()

    test_velocity_error_north()
    print()

    test_attitude_error_pitch()
    print()

    test_attitude_error_yaw()
    print()

    test_quat_sign_flip()
    print()

    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)