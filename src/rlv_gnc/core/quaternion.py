"""
Quaternion operations — Numba-compatible (plain float64 arrays, no Python objects).

Convention: Hamilton, scalar-first q = [q0, q1, q2, q3], q_{I←B} rotates from Body to Inertial.
This is the standard aerospace convention (JPL, Markley, etc.).
- q = [cos(θ/2), sin(θ/2) * e] where e is rotation axis
- DCM C_{I/B}(q) rotates body-frame vector to inertial frame: v_I = C(q) @ v_B
- Quaternion multiplication: q ⊗ p applies p then q
"""

import numpy as np

try:
    import numba as nb
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    # Define a no-op decorator
    def njit(*args, **kwargs):
        def wrapper(func):
            return func
        return wrapper
    nb = type("nb", (), {"njit": njit})()


@nb.njit(cache=True, fastmath=False)
def quat_mul(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Quaternion multiplication q ⊗ p (Hamilton, scalar-first)."""
    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]
    p0, p1, p2, p3 = p[0], p[1], p[2], p[3]
    out = np.empty(4)
    out[0] = q0 * p0 - q1 * p1 - q2 * p2 - q3 * p3
    out[1] = q0 * p1 + q1 * p0 + q2 * p3 - q3 * p2
    out[2] = q0 * p2 - q1 * p3 + q2 * p0 + q3 * p1
    out[3] = q0 * p3 + q1 * p2 - q2 * p1 + q3 * p0
    return out


@nb.njit(cache=True, fastmath=False)
def quat_conj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate."""
    out = np.empty(4)
    out[0] = q[0]
    out[1] = -q[1]
    out[2] = -q[2]
    out[3] = -q[3]
    return out


@nb.njit(cache=True, fastmath=False)
def quat_norm(q: np.ndarray) -> float:
    """Quaternion norm."""
    return np.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])


@nb.njit(cache=True, fastmath=False)
def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion to unit length."""
    n = quat_norm(q)
    out = np.empty(4)
    out[0] = q[0] / n
    out[1] = q[1] / n
    out[2] = q[2] / n
    out[3] = q[3] / n
    return out


@nb.njit(cache=True, fastmath=False)
def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Direction cosine matrix C_{I/B}(q) — rotates body vector to inertial frame.

    For q = [q0, q1, q2, q3] with q_{I←B} convention (Hamilton, scalar-first):
    C = (q0² - qv·qv)I + 2 qv qv^T + 2 q0 [qv×]
    where [qv×] is the skew-symmetric matrix: [qv×] = [[0, -q3, q2], [q3, 0, -q1], [-q2, q1, 0]]
    """
    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]
    qv_dot_qv = q1 * q1 + q2 * q2 + q3 * q3
    s = q0 * q0 - qv_dot_qv

    C = np.empty((3, 3))
    C[0, 0] = s + 2 * q1 * q1
    C[0, 1] = 2 * (q1 * q2 - q0 * q3)   # Note: MINUS
    C[0, 2] = 2 * (q1 * q3 + q0 * q2)   # Note: PLUS

    C[1, 0] = 2 * (q1 * q2 + q0 * q3)   # Note: PLUS
    C[1, 1] = s + 2 * q2 * q2
    C[1, 2] = 2 * (q2 * q3 - q0 * q1)   # Note: MINUS

    C[2, 0] = 2 * (q1 * q3 - q0 * q2)   # Note: MINUS
    C[2, 1] = 2 * (q2 * q3 + q0 * q1)   # Note: PLUS
    C[2, 2] = s + 2 * q3 * q3

    return C


@nb.njit(cache=True, fastmath=False)
def dcm_to_quat(C: np.ndarray) -> np.ndarray:
    """Convert DCM to quaternion (scalar-first, q_{I←B}). Assumes proper rotation matrix."""
    # Shepperd's method for numerical stability
    tr = C[0, 0] + C[1, 1] + C[2, 2]
    q = np.empty(4)

    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q[0] = 0.25 * s
        q[1] = (C[2, 1] - C[1, 2]) / s
        q[2] = (C[0, 2] - C[2, 0]) / s
        q[3] = (C[1, 0] - C[0, 1]) / s
    elif C[0, 0] > C[1, 1] and C[0, 0] > C[2, 2]:
        s = np.sqrt(1.0 + C[0, 0] - C[1, 1] - C[2, 2]) * 2
        q[0] = (C[2, 1] - C[1, 2]) / s
        q[1] = 0.25 * s
        q[2] = (C[0, 1] + C[1, 0]) / s
        q[3] = (C[0, 2] + C[2, 0]) / s
    elif C[1, 1] > C[2, 2]:
        s = np.sqrt(1.0 + C[1, 1] - C[0, 0] - C[2, 2]) * 2
        q[0] = (C[0, 2] - C[2, 0]) / s
        q[1] = (C[0, 1] + C[1, 0]) / s
        q[2] = 0.25 * s
        q[3] = (C[1, 2] + C[2, 1]) / s
    else:
        s = np.sqrt(1.0 + C[2, 2] - C[0, 0] - C[1, 1]) * 2
        q[0] = (C[1, 0] - C[0, 1]) / s
        q[1] = (C[0, 2] + C[2, 0]) / s
        q[2] = (C[1, 2] + C[2, 1]) / s
        q[3] = 0.25 * s

    return quat_normalize(q)


@nb.njit(cache=True, fastmath=False)
def quat_exp(v: np.ndarray) -> np.ndarray:
    """Exponential map: so(3) vector -> unit quaternion."""
    theta = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    q = np.empty(4)
    if theta < 1e-12:
        q[0] = 1.0
        q[1] = 0.5 * v[0]
        q[2] = 0.5 * v[1]
        q[3] = 0.5 * v[2]
    else:
        half_theta = 0.5 * theta
        s = np.sin(half_theta) / theta
        q[0] = np.cos(half_theta)
        q[1] = s * v[0]
        q[2] = s * v[1]
        q[3] = s * v[2]
    return q


@nb.njit(cache=True, fastmath=False)
def quat_log(q: np.ndarray) -> np.ndarray:
    """Logarithm map: unit quaternion -> so(3) vector."""
    q = quat_normalize(q)
    qv_norm = np.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    v = np.empty(3)
    if qv_norm < 1e-12:
        v[0] = 2.0 * q[1]
        v[1] = 2.0 * q[2]
        v[2] = 2.0 * q[3]
    else:
        theta = 2.0 * np.arctan2(qv_norm, q[0])
        scale = theta / qv_norm
        v[0] = scale * q[1]
        v[1] = scale * q[2]
        v[2] = scale * q[3]
    return v


@nb.njit(cache=True, fastmath=False)
def quat_error(q_true: np.ndarray, q_est: np.ndarray) -> np.ndarray:
    """Error quaternion: δq = q_est⁻¹ ⊗ q_true (body-frame error)."""
    q_est_conj = quat_conj(q_est)
    return quat_mul(q_est_conj, q_true)


@nb.njit(cache=True, fastmath=False)
def quat_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """
    Quaternion that rotates v_from to v_to.

    Returns q such that C(q) @ v_from = v_to (both vectors normalized).
    Uses the standard formula: q = [1 + v_from·v_to, v_from × v_to] normalized,
    with special case for anti-parallel vectors.
    """
    # Normalize inputs
    v_from_norm = np.sqrt(v_from[0]*v_from[0] + v_from[1]*v_from[1] + v_from[2]*v_from[2])
    v_to_norm = np.sqrt(v_to[0]*v_to[0] + v_to[1]*v_to[1] + v_to[2]*v_to[2])

    if v_from_norm < 1e-12 or v_to_norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])

    v_from_u = np.array([v_from[0]/v_from_norm, v_from[1]/v_from_norm, v_from[2]/v_from_norm])
    v_to_u = np.array([v_to[0]/v_to_norm, v_to[1]/v_to_norm, v_to[2]/v_to_norm])

    dot = v_from_u[0]*v_to_u[0] + v_from_u[1]*v_to_u[1] + v_from_u[2]*v_to_u[2]

    # Handle anti-parallel case (180 degree rotation)
    if dot < -0.999999:
        # Choose an arbitrary perpendicular axis
        if abs(v_from_u[0]) < 0.9:
            axis = np.array([1.0, 0.0, 0.0])
        else:
            axis = np.array([0.0, 1.0, 0.0])
        # Cross product v_from_u × axis
        cross = np.array([
            v_from_u[1]*axis[2] - v_from_u[2]*axis[1],
            v_from_u[2]*axis[0] - v_from_u[0]*axis[2],
            v_from_u[0]*axis[1] - v_from_u[1]*axis[0]
        ])
        cross_norm = np.sqrt(cross[0]*cross[0] + cross[1]*cross[1] + cross[2]*cross[2])
        if cross_norm > 1e-12:
            cross = cross / cross_norm
        return np.array([0.0, cross[0], cross[1], cross[2]])

    # Standard case
    # Cross product v_from × v_to
    cross = np.array([
        v_from_u[1]*v_to_u[2] - v_from_u[2]*v_to_u[1],
        v_from_u[2]*v_to_u[0] - v_from_u[0]*v_to_u[2],
        v_from_u[0]*v_to_u[1] - v_from_u[1]*v_to_u[0]
    ])

    s = np.sqrt((1.0 + dot) * 2.0)
    q = np.empty(4)
    q[0] = s * 0.5
    q[1] = cross[0] / s
    q[2] = cross[1] / s
    q[3] = cross[2] / s

    return q


# Non-Numba helpers for testing/initialization
def random_quat(rng: np.random.Generator | None = None) -> np.ndarray:
    """Generate random unit quaternion."""
    if rng is None:
        rng = np.random.default_rng()
    # Uniform sampling on S^3
    u = rng.random(3)
    q = np.empty(4)
    q[0] = np.sqrt(1 - u[0]) * np.sin(2 * np.pi * u[1])
    q[1] = np.sqrt(1 - u[0]) * np.cos(2 * np.pi * u[1])
    q[2] = np.sqrt(u[0]) * np.sin(2 * np.pi * u[2])
    q[3] = np.sqrt(u[0]) * np.cos(2 * np.pi * u[2])
    return q