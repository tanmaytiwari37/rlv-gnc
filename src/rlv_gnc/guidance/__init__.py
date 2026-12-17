"""
RLV GNC Guidance Module

Convex optimization-based guidance algorithms:
- 3-DOF Lossless Convexification (LCvx)
- 6-DOF Sequential Convex Programming (SCvx)
"""

from .lcvx_3dof import (
    LCvX3DOF,
    LCvX3DOFConfig,
    solve_lcvx_3dof,
)
from .replanner import (
    GuidanceReplanner,
    ReplanConfig,
)
from .scvx_6dof import (
    SCvX6DOF,
    SCvX6DOFConfig,
    solve_scvx_6dof,
)
from .trajectory import (
    Trajectory,
    TrajectoryPoint,
)

__all__ = [
    "LCvX3DOF",
    "LCvX3DOFConfig",
    "solve_lcvx_3dof",
    "SCvX6DOF",
    "SCvX6DOFConfig",
    "solve_scvx_6dof",
    "Trajectory",
    "TrajectoryPoint",
    "GuidanceReplanner",
    "ReplanConfig",
]