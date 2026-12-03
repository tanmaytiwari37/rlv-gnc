"""
RLV GNC Core Module

Frame Conventions (documented here to avoid sign/frame bugs):
============================================================
- Inertial frame I (UEN): x Up, y East, z North — landing-site-fixed, flat Earth
- Body frame B: x_B along vehicle longitudinal axis (nose forward), engine at r_T,B = [-ℓ_T, 0, 0]^T
- Quaternion: Hamilton convention, scalar-first q = [q0, qv], q_{I←B} (rotates vector from B to I)
  - DCM: C_{I/B}(q) = (q0² - qv·qv)I + 2 qv qv^T + 2 q0 [qv×]
  - v_I = C_{I/B}(q) v_B  (rotate body vector to inertial)
  - q ⊗ p = [q0 p0 - qv·pv, q0 pv + p0 qv + qv × pv] (applies p then q)
"""

from .integrator import (
    rk4_integrate_generic,
    rk4_integrate_with_history_generic,
    rk4_step_generic,
)
from .quaternion import (
    dcm_to_quat,
    quat_conj,
    quat_error,
    quat_exp,
    quat_log,
    quat_mul,
    quat_norm,
    quat_normalize,
    quat_to_dcm,
)

__all__ = [
    "dcm_to_quat",
    "quat_conj",
    "quat_error",
    "quat_exp",
    "quat_log",
    "quat_mul",
    "quat_norm",
    "quat_normalize",
    "quat_to_dcm",
    "rk4_integrate_generic",
    "rk4_integrate_with_history_generic",
    "rk4_step_generic",
]