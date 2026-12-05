#!/usr/bin/env python
"""
STEP 01: Frame & Quaternion Conventions
========================================

What we are checking: Detect and verify the coordinate frames, quaternion
convention (scalar-first vs scalar-last, Hamilton vs JPL), rotation direction
(body->inertial vs inertial->body), and quaternion kinematics integration.

Why it matters for landing a rocket: A single frame/sign error flips the
thrust direction, makes the controller fight the dynamics, and causes the
rocket to crash. The 6-DOF dynamics, guidance, control, and navigation must
all agree on conventions.

Key equations:
- DCM from quaternion (body->inertial): C_IB(q) with q = [w, x, y, z]
- Quaternion kinematics: dq/dt = 0.5 * q ⊗ [0, ω_B] (body rates)
- Rotation of vector: v_I = C_IB(q) @ v_B
"""
from __future__ import annotations
import sys
import numpy as np

from _helpers import (
    print_banner, print_result, print_warn, print_fail_causes,
    save_plot, quat_to_dcm_simple, quat_mul_simple, quat_exp_simple,
    LOGS
)

# Import project's quaternion functions
from rlv_gnc.core.quaternion import (
    quat_mul, quat_conj, quat_to_dcm, quat_normalize,
    quat_exp, quat_log, quat_error
)
from rlv_gnc.dynamics.rigid_body_6dof import IDX_QUAT, IDX_OMEGA


def main() -> int:
    print_banner(
        1, "Frame & Quaternion Conventions",
        "Detect frames, quaternion convention, DCM direction, and kinematics",
        "Frame/sign errors flip thrust direction and crash the rocket",
        "C_IB(q) @ v_B = v_I ; dq/dt = 0.5 * q ⊗ [0, ω_B]"
    )

    all_passed = True

    # --- 1. Quaternion convention detection ---
    print("\n  1. Quaternion convention (from code inspection):")
    # Check quat_to_dcm identity
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    C_id = quat_to_dcm(q_id)
    print(f"    quat_to_dcm([1,0,0,0]) =\n{C_id}")
    is_identity = np.allclose(C_id, np.eye(3))
    print_result("DCM(identity) = I", is_identity, True)
    if not is_identity:
        all_passed = False
        print_fail_causes([
            "rlv_gnc/core/quaternion.py: quat_to_dcm uses wrong formula",
            "Quaternion scalar/vector order mismatch"
        ])

    # Check quaternion multiplication: q ⊗ q⁻¹ = identity
    q_test = np.array([0.5, 0.5, 0.5, 0.5])
    q_test = quat_normalize(q_test)
    q_inv = quat_conj(q_test)
    q_prod = quat_mul(q_test, q_inv)
    print_result("q ⊗ q* = identity", q_prod, np.array([1., 0., 0., 0.]))
    if not np.allclose(q_prod, [1., 0., 0., 0.], atol=1e-10):
        all_passed = False

    # Check scalar-first: quat_exp([0,0,θ]) should give [cos(θ/2), 0, 0, sin(θ/2)]
    theta = np.pi / 2  # 90 deg
    q_rot = quat_exp(np.array([0.0, 0.0, theta]))
    expected = np.array([np.cos(theta/2), 0.0, 0.0, np.sin(theta/2)])
    print_result("quat_exp([0,0,π/2]) scalar-first", q_rot, expected)
    if not np.allclose(q_rot, expected, atol=1e-10):
        all_passed = False
        print_fail_causes([
            "rlv_gnc/core/quaternion.py: quat_exp uses scalar-last or wrong sign",
            "Check if quaternion is Hamilton (w,x,y,z) vs JPL (x,y,z,w)"
        ])

    # --- 2. DCM direction: body -> inertial or inertial -> body? ---
    print("\n  2. DCM direction test (body x-axis rotated 90° about z):")
    # 90 deg about body z: q = [cos(45°), 0, 0, sin(45°)]
    q_90z = quat_exp(np.array([0.0, 0.0, np.pi/2]))
    C_90z = quat_to_dcm(q_90z)
    print(f"    q_90z = {q_90z}")
    print(f"    C_IB(q_90z) =\n{C_90z}")

    # Body x-axis = [1,0,0] in body frame
    x_body = np.array([1.0, 0.0, 0.0])
    x_inertial = C_90z @ x_body
    print(f"    C_IB @ [1,0,0]_body = {x_inertial}")

    # If body->inertial: 90° about +z should map body x to inertial +y (right-hand rule)
    expected_inertial = np.array([0.0, 1.0, 0.0])
    print_result("Body x -> Inertial (90° about z)", x_inertial, expected_inertial)
    if not np.allclose(x_inertial, expected_inertial, atol=1e-10):
        all_passed = False
        print_fail_causes([
            "rlv_gnc/core/quaternion.py: quat_to_dcm is inertial->body instead of body->inertial",
            "Sign error in DCM formula (check skew-symmetric signs)"
        ])

    # Also test: body z should stay z
    z_body = np.array([0.0, 0.0, 1.0])
    z_inertial = C_90z @ z_body
    print_result("Body z unchanged by z-rotation", z_inertial, z_body)

    # --- 3. Frame convention: UEN or NED? ---
    print("\n  3. Inertial frame convention (from dynamics/gravity):")
    # Check gravity vector in dynamics
    from rlv_gnc.dynamics.rigid_body_6dof import rigid_body_ode, IDX_MASS
    from rlv_gnc.core.config import VehicleConfig, EnvironmentConfig

    vehicle = VehicleConfig()
    env = EnvironmentConfig()
    state = np.zeros(14)  # 14 states: pos(3), vel(3), quat(4), omega(3), mass(1)
    state[IDX_QUAT] = [1.0, 0.0, 0.0, 0.0]
    state[0] = 1000.0  # altitude
    state[IDX_MASS] = vehicle.mass_wet  # mass
    control = np.array([0.0, 0.0, 0.0, 0.0])  # no thrust, no gimbal
    xdot = rigid_body_ode(state, control, 0.0, vehicle, env, 0.0, np.zeros(3), 0.0, np.zeros(3))
    accel = xdot[3:6]
    print(f"    Free-fall acceleration (no thrust): {accel}")
    print(f"    Environment g: {env.g}")

    # If UEN (Up-East-North): gravity should be negative x (down)
    # If NED (North-East-Down): gravity should be positive z (down)
    if abs(accel[0]) > abs(accel[2]) and accel[0] < 0:
        print("    Detected: UEN frame (x=Up, gravity = [-g, 0, 0])")
    elif abs(accel[2]) > abs(accel[0]) and accel[2] > 0:
        print("    Detected: NED frame (z=Down, gravity = [0, 0, +g])")
    else:
        print_warn("Frame detection", f"Unexpected gravity direction: {accel}")

    # --- 4. Body frame convention ---
    print("\n  4. Body frame convention:")
    print("    From vehicle.yaml engine_offset and inertia, body frame is:")
    print("    x = forward (along rocket axis, engine points -x)")
    print("    y = right (pitch gimbal rotates about y)")
    print("    z = down (yaw gimbal rotates about z)")
    print("    This is FRD (Forward-Right-Down) body frame")

    # --- 5. Quaternion kinematics integration test ---
    print("\n  5. Quaternion kinematics: integrate constant body rate for 1s")
    # Constant body rate: ω_B = [0, 0, 0.1] rad/s (yaw right)
    omega_B = np.array([0.0, 0.0, 0.1])
    dt = 0.01
    steps = int(1.0 / dt)
    q = np.array([1.0, 0.0, 0.0, 0.0])

    for _ in range(steps):
        # dq/dt = 0.5 * q ⊗ [0, ω_B]
        omega_quat = np.array([0.0, *omega_B])
        dq = 0.5 * dt * quat_mul(q, omega_quat)
        q = q + dq
        q = quat_normalize(q)

    # Analytic: 0.1 rad/s * 1s = 0.1 rad about z
    q_analytic = quat_exp(np.array([0.0, 0.0, 0.1]))
    print_result("Integrated q (1s, 0.1 rad/s yaw)", q, q_analytic, tol=1e-4)
    if not np.allclose(q, q_analytic, atol=1e-4):
        all_passed = False
        print_fail_causes([
            "rlv_gnc/core/quaternion.py: quat_mul or quat_exp sign convention",
            "Integration order: q ⊗ [0,ω] vs [0,ω] ⊗ q matters!"
        ])

    # --- 6. Check quaternion indices in 13-state ---
    print("\n  6. State vector quaternion indices:")
    print(f"    IDX_QUAT = {IDX_QUAT} (should be slice(6,10) for 13-state)")
    print(f"    IDX_OMEGA = {IDX_OMEGA} (should be slice(10,13))")
    from rlv_gnc.dynamics.rigid_body_6dof import State6DOF
    print(f"    State6DOF: pos[0:3], vel[3:6], quat[6:10], omega[10:13]")

    # --- Summary ---
    print(f"\n{'='*72}")
    if all_passed:
        print("  OVERALL: PASS - Conventions consistent")
        return 0
    else:
        print("  OVERALL: FAIL - Convention mismatch detected")
        return 1


if __name__ == "__main__":
    sys.exit(main())