"""
RLV GNC Control Module

Time-Varying LQR (TV-LQR) for trajectory tracking.
"""

from .tv_lqr import (
    TVLQR,
    TVLQRConfig,
    compute_tvlqr_gains,
    solve_riccati_backward,
)

__all__ = [
    "TVLQR",
    "TVLQRConfig",
    "compute_tvlqr_gains",
    "solve_riccati_backward",
]