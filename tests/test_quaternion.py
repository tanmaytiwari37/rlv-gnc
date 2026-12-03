"""
Unit tests for quaternion operations.
"""

import numpy as np
import pytest

from rlv_gnc.core.quaternion import (
    dcm_to_quat,
    quat_conj,
    quat_error,
    quat_exp,
    quat_log,
    quat_mul,
    quat_norm,
    quat_normalize,
    quat_to_dcm,
    random_quat,
)


class TestQuaternion:
    """Test quaternion algebra."""

    def test_mul_identity(self):
        """q ⊗ [1,0,0,0] = q."""
        q = np.array([0.5, 0.5, 0.5, 0.5])
        q = q / np.linalg.norm(q)
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        result = quat_mul(q, identity)
        np.testing.assert_allclose(result, q, atol=1e-10)

    def test_mul_inverse(self):
        """q ⊗ q* = [1,0,0,0]."""
        q = np.array([0.5, 0.5, 0.5, 0.5])
        q = q / np.linalg.norm(q)
        q_conj = quat_conj(q)
        result = quat_mul(q, q_conj)
        np.testing.assert_allclose(result, [1.0, 0.0, 0.0, 0.0], atol=1e-10)

    def test_norm(self):
        """Norm of unit quaternion is 1."""
        q = random_quat()
        assert abs(quat_norm(q) - 1.0) < 1e-10

    def test_normalize(self):
        """Normalize produces unit quaternion."""
        q = np.array([2.0, 3.0, 4.0, 5.0])
        q_n = quat_normalize(q)
        assert abs(quat_norm(q_n) - 1.0) < 1e-10

    def test_dcm_orthogonal(self):
        """DCM from quaternion is orthogonal with det=1."""
        q = random_quat()
        C = quat_to_dcm(q)
        # C C^T = I
        np.testing.assert_allclose(C @ C.T, np.eye(3), atol=1e-10)
        # det(C) = 1
        assert abs(np.linalg.det(C) - 1.0) < 1e-10

    def test_dcm_round_trip(self):
        """quat -> DCM -> quat recovers original (up to sign)."""
        q = random_quat()
        C = quat_to_dcm(q)
        q_recovered = dcm_to_quat(C)
        # Quaternions q and -q represent same rotation
        dot = np.dot(q, q_recovered)
        assert abs(abs(dot) - 1.0) < 1e-10

    def test_exp_log_round_trip(self):
        """exp(log(q)) = q for small angles."""
        v = np.array([0.1, 0.2, -0.1])
        q = quat_exp(v)
        v_recovered = quat_log(q)
        np.testing.assert_allclose(v, v_recovered, atol=1e-10)

    def test_log_exp_round_trip(self):
        """log(exp(v)) = v for small angles."""
        v = np.array([0.1, -0.2, 0.05])
        q = quat_exp(v)
        v_recovered = quat_log(q)
        np.testing.assert_allclose(v, v_recovered, atol=1e-10)

    def test_error_quaternion(self):
        """Error quaternion δq = q_est⁻¹ ⊗ q_true."""
        q_true = random_quat()
        q_est = random_quat()
        delta_q = quat_error(q_true, q_est)
        # q_true = q_est ⊗ δq
        q_reconstructed = quat_mul(q_est, delta_q)
        dot = np.dot(q_true, q_reconstructed)
        assert abs(abs(dot) - 1.0) < 1e-10

    def test_small_angle_exp(self):
        """exp(v) ≈ [1, v/2] for small v."""
        v = np.array([1e-6, 2e-6, -1e-6])
        q = quat_exp(v)
        assert abs(q[0] - 1.0) < 1e-10
        np.testing.assert_allclose(q[1:], 0.5 * v, atol=1e-10)


class TestDCMProperties:
    """Test DCM properties more thoroughly."""

    def test_dcm_rotate_vector(self):
        """DCM correctly rotates vectors."""
        # 90 deg rotation about z-axis
        q = np.array([np.sqrt(2)/2, 0, 0, np.sqrt(2)/2])
        C = quat_to_dcm(q)
        v_body = np.array([1.0, 0.0, 0.0])
        v_inertial = C @ v_body
        np.testing.assert_allclose(v_inertial, [0.0, 1.0, 0.0], atol=1e-10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])