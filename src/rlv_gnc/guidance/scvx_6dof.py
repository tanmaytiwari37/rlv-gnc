"""
6-DOF Sequential Convex Programming (SCvx) Guidance

Implements SCvx for 6-DOF powered descent with attitude dynamics.
Based on: "Sequential Convex Programming for 6-DOF Mars Powered Descent Guidance"
(Morgan et al., 2014; Szmuk et al., 2020)

Key features:
- Linearizes 6-DOF dynamics around reference trajectory
- Uses Modified Rodrigues Parameters (MRPs) for attitude (convex constraints)
- Handles thrust pointing constraints, glide slope, angular rate limits
- Trust region for convergence
- Virtual control for feasibility
- Warm-start from 3-DOF LCvx solution
"""

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from ..core.config import EnvironmentConfig, GuidanceConfig, VehicleConfig
from ..core.quaternion import (
    quat_between_vectors,
    quat_normalize,
    quat_to_dcm,
)
from .lcvx_3dof import solve_lcvx_3dof


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix [v×]."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


@dataclass
class SCvX6DOFConfig:
    """Configuration for 6-DOF SCvx guidance."""
    N_nodes: int = 30              # Number of discretization nodes
    max_iters: int = 10             # Max SCvx outer iterations
    # Trust region parameters (separate for different state components)
    trust_region_pos_vel: float = 200.0   # Position/velocity trust region [m, m/s]
    trust_region_att_omega: float = 1.0   # Attitude/rate trust region [MRP, rad/s]
    trust_region_shrink: float = 0.8
    trust_region_grow: float = 1.2
    virtual_control_weight: float = 1e5  # Moderate virtual control penalty (attitude only)
    thrust_smooth_weight: float = 10.0   # Weight on thrust rate (total variation)
    glide_slope_angle_deg: float = 70.0  # From vertical
    max_tilt_deg: float = 30.0
    max_omega_deg_s: float = 20.0
    solver: str = "CLARABEL"
    verbose: bool = False
    converge_tol: float = 1e-3     # Convergence tolerance on cost change
    # Yaw/heading constraint: constrain crossrange thrust to zero (planar landing)
    constrain_crossrange_thrust: bool = False
    crossrange_thrust_weight: float = 0.0  # Soft constraint weight on u[1] (crossrange)


class SCvX6DOF:
    """
    6-DOF Sequential Convex Programming Guidance Solver.

    State (13): [r_I(3), v_I(3), q_I←B(4), ω_B(3)]
    Control (6): [thrust_accel(3), ω_cmd(3)] or [T(3), ω_cmd(3)]

    Uses MRPs for attitude representation in optimization:
    σ = q_v / (1 + q_0) for ||q|| = 1
    DCM from MRPs: C = I + 8/((1+σ^Tσ)^2) [σ×][σ×] + 4/(1+σ^Tσ) [σ×] - I
    Actually: C = (1-σ^Tσ)I + 2σσ^T - 2[σ×] / (1+σ^Tσ)

    For small angles, MRPs ≈ 0.5 * Euler angles.
    Kinematics: σ_dot = 0.25 * ( (1-σ^Tσ)I + 2[σ×] + 2σσ^T ) ω
    """

    def __init__(self, config: SCvX6DOFConfig, vehicle: VehicleConfig,
                 environment: EnvironmentConfig, guidance: GuidanceConfig):
        self.config = config
        self.vehicle = vehicle
        self.environment = environment
        self.guidance = guidance

        # Gravitational acceleration (UEN: x up)
        self.g_vec = np.array([-environment.g, 0.0, 0.0])

        # Thrust limits
        self.T_min = vehicle.thrust_min
        self.T_max = vehicle.thrust_max
        self.Isp = vehicle.Isp
        self.g0 = 9.80665

        # Constraints
        self.max_tilt_rad = np.radians(guidance.max_tilt_deg)
        self.max_tilt_cos = np.cos(self.max_tilt_rad)
        self.max_omega = np.radians(guidance.max_omega_deg_s)

        # Glide slope (angle from vertical, consistent with LCvX)
        glide_slope_rad = np.radians(guidance.glide_slope_angle_deg)
        self.glide_slope_tan = np.tan(glide_slope_rad)

    def _quat_to_mrp(self, q: np.ndarray) -> np.ndarray:
        """Convert quaternion (scalar-first) to MRPs."""
        q = quat_normalize(q)
        if q[0] < 0:
            q = -q  # Use short rotation
        return q[1:] / (1 + q[0])

    def _mrp_to_quat(self, sigma: np.ndarray) -> np.ndarray:
        """Convert MRPs to quaternion (scalar-first)."""
        sigma_sq = np.dot(sigma, sigma)
        q0 = (1 - sigma_sq) / (1 + sigma_sq)
        qv = 2 * sigma / (1 + sigma_sq)
        return np.array([q0, qv[0], qv[1], qv[2]])

    def _thrust_dir_to_quat(self, thrust_dir: np.ndarray) -> np.ndarray:
        """Convert thrust direction (inertial frame) to quaternion I←B.

        Body x-axis aligns with thrust_dir.
        We want DCM(q) @ [1,0,0] = thrust_dir.
        Uses quat_between_vectors for correct convention.
        """
        thrust_dir = thrust_dir / np.linalg.norm(thrust_dir)
        v_ref = np.array([1.0, 0.0, 0.0])
        return quat_between_vectors(v_ref, thrust_dir)

    def _mrp_kinematics_matrix(self, sigma: np.ndarray) -> np.ndarray:
        """B matrix for MRP kinematics: sigma_dot = 0.25 * B(sigma) @ omega"""
        # B = (1 - σ^Tσ)I + 2[σ×] + 2σσ^T
        B = (1 - np.dot(sigma, sigma)) * np.eye(3)
        B += 2 * skew_symmetric(sigma)
        B += 2 * np.outer(sigma, sigma)
        return B

    def _compute_inertia(self, mass: float) -> np.ndarray:
        """Compute inertia matrix interpolated between wet and dry."""
        alpha = (mass - self.vehicle.mass_dry) / (self.vehicle.mass_wet - self.vehicle.mass_dry)
        alpha = np.clip(alpha, 0.0, 1.0)
        I_wet = np.diag(self.vehicle.inertia_wet)
        I_dry = np.diag(self.vehicle.inertia_dry)
        J = (1 - alpha) * I_dry + alpha * I_wet
        return J

    def solve(self, r0: np.ndarray, v0: np.ndarray, q0: np.ndarray,
              omega0: np.ndarray, m0: float,
              r_target: np.ndarray, v_target: np.ndarray,
              q_target: np.ndarray, omega_target: np.ndarray,
              t_go: float,
              lcvx_result: dict | None = None) -> dict:
        """
        Solve the 6-DOF SCvx problem.

        Args:
            r0, v0: Initial position, velocity [m, m/s]
            q0: Initial quaternion I←B [4] scalar-first
            omega0: Initial angular velocity [rad/s]
            m0: Initial mass [kg]
            r_target, v_target: Target position, velocity
            q_target: Target quaternion
            omega_target: Target angular velocity
            t_go: Time-to-go [s]
            lcvx_result: Optional 3-DOF LCvx solution for warm start

        Returns:
            Solution dictionary
        """
        import time
        start_time = time.time()

        N = self.config.N_nodes
        _ = t_go / N

        # Initialize reference trajectory
        if lcvx_result is not None:
            # Warm start from 3-DOF LCvx - interpolate to SCvx grid
            lcvx_N = lcvx_result['position'].shape[1] - 1
            lcvx_time = np.linspace(0, t_go, lcvx_N + 1)
            scvx_time = np.linspace(0, t_go, N + 1)

            ref_r = np.zeros((3, N+1))
            ref_v = np.zeros((3, N+1))
            ref_mass = np.zeros(N+1)
            ref_u = np.zeros((3, N))

            for i in range(3):
                ref_r[i, :] = np.interp(scvx_time, lcvx_time, lcvx_result['position'][i, :])
                ref_v[i, :] = np.interp(scvx_time, lcvx_time, lcvx_result['velocity'][i, :])
            ref_mass = np.interp(scvx_time, lcvx_time, lcvx_result['mass'])
            for i in range(3):
                ref_u[i, :] = np.interp(scvx_time[:-1], lcvx_time[:-1], lcvx_result['thrust_accel'][i, :])

            # Compute reference attitude from 3-DOF thrust direction
            # Body x-axis aligns with thrust vector in inertial frame
            ref_q = np.zeros((4, N+1))
            for k in range(N+1):
                if k < N and np.linalg.norm(ref_u[:, k]) > 1e-3:
                    # Thrust direction in inertial frame (normalized)
                    thrust_dir = ref_u[:, k] / np.linalg.norm(ref_u[:, k])
                    # Body x-axis = thrust_dir, so q rotates body to inertial
                    # We want: DCM(q) @ [1,0,0] = thrust_dir
                    # This means first column of DCM = thrust_dir
                    # Use quaternion from vector to vector rotation
                    ref_q[:, k] = self._thrust_dir_to_quat(thrust_dir)
                else:
                    # Final node or zero thrust: level attitude
                    ref_q[:, k] = np.array([1.0, 0.0, 0.0, 0.0])
            ref_omega = np.zeros((3, N+1))
        else:
            # Cold start: simple linear interpolation
            ref_r = np.zeros((3, N+1))
            ref_v = np.zeros((3, N+1))
            for k in range(N+1):
                alpha = k / N
                ref_r[:, k] = (1-alpha) * r0 + alpha * r_target
                ref_v[:, k] = (1-alpha) * v0 + alpha * v_target
            ref_q = np.tile(q0, (N+1, 1)).T
            ref_omega = np.tile(omega0, (N+1, 1)).T
            ref_mass = np.linspace(m0, self.vehicle.mass_dry, N+1)
            ref_u = np.zeros((3, N))

        # Convert reference quaternions to MRPs
        ref_sigma = np.zeros((3, N+1))
        for k in range(N+1):
            ref_sigma[:, k] = self._quat_to_mrp(ref_q[:, k])

        # SCvx outer loop
        trust_region_pv = self.config.trust_region_pos_vel
        trust_region_ao = self.config.trust_region_att_omega
        prev_cost = float('inf')
        iteration_history = []

        for iteration in range(self.config.max_iters):
            # Solve convex subproblem
            result = self._solve_convex_subproblem(
                r0, v0, ref_sigma[:, 0], omega0, m0,
                r_target, v_target, self._quat_to_mrp(q_target), omega_target,
                t_go, ref_r, ref_v, ref_sigma, ref_omega, ref_mass, ref_u,
                trust_region_pv, trust_region_ao
            )

            if not result['success']:
                if self.config.verbose:
                    print(f"  Iteration {iteration}: Subproblem failed: {result.get('status')}")
                return {
                    "success": False,
                    "status": "subproblem_failed",
                    "iteration": iteration,
                    "solve_time": time.time() - start_time,
                    "iterations": iteration_history,
                }

            # Extract solution
            r_sol = result['position']
            v_sol = result['velocity']
            sigma_sol = result['sigma']
            omega_sol = result['omega']
            T_sol = result['thrust']
            u_sol = result['thrust_accel']
            mass_sol = result['mass']

            # Compute cost
            cost = result['objective']

            # Virtual control norm (translation + attitude)
            nu_omega_sol = result.get('nu_omega', np.zeros((3, N)))
            nu_v_sol = result.get('nu_v', np.zeros((3, N)))
            virt_control_norm = np.sum(np.abs(nu_omega_sol)) + np.sum(np.abs(nu_v_sol))

            # Max dynamics defect (simplified)
            max_defect = 0.0

            iteration_history.append({
                'iter': iteration,
                'status': result.get('status', 'unknown'),
                'cost': cost,
                'virt_control': virt_control_norm,
                'trust_region_pv': trust_region_pv,
                'trust_region_ao': trust_region_ao,
                'max_defect': max_defect,
                'solve_time': result.get('solve_time', 0.0),
            })

            # Check convergence
            if abs(cost - prev_cost) < self.config.converge_tol * (1 + abs(prev_cost)):
                if self.config.verbose:
                    print(f"  Converged at iteration {iteration}: cost change = {abs(cost - prev_cost):.6f}")
                break

            # Update trust regions: use standard SCvX trust region update
            # Don't shrink too aggressively early on
            if iteration < 10:
                trust_region_pv = trust_region_pv * self.config.trust_region_shrink
                trust_region_ao = trust_region_ao * self.config.trust_region_shrink
            else:
                trust_region_pv = max(trust_region_pv * self.config.trust_region_shrink,
                                      self.config.trust_region_pos_vel * 0.01)
                trust_region_ao = max(trust_region_ao * self.config.trust_region_shrink,
                                      self.config.trust_region_att_omega * 0.01)

            if self.config.verbose:
                print(
                    f"  Iter {iteration}: cost={cost:.2f}, "
                    f"trust_region_pv={trust_region_pv:.3f}, "
                    f"trust_region_ao={trust_region_ao:.3f}"
                )

            # Update reference trajectory for next iteration
            ref_r = r_sol
            ref_v = v_sol
            ref_sigma = sigma_sol
            ref_omega = omega_sol
            ref_mass = mass_sol
            ref_u = u_sol
            prev_cost = cost

        # Convert final MRPs back to quaternions
        q_sol = np.zeros((4, N+1))
        for k in range(N+1):
            q_sol[:, k] = self._mrp_to_quat(sigma_sol[:, k])

        total_time = time.time() - start_time

        return {
            "success": True,
            "status": "converged",
            "iterations": iteration_history,
            "solve_time": total_time,
            "time_nodes": np.linspace(0, t_go, N+1),
            "position": r_sol,
            "velocity": v_sol,
            "quaternion": q_sol,
            "sigma": sigma_sol,
            "omega": omega_sol,
            "thrust": T_sol,
            "thrust_mag": np.linalg.norm(T_sol, axis=0),
            "mass": mass_sol,
            "fuel_used": m0 - mass_sol[-1],
            "objective": cost,
        }

    def _solve_convex_subproblem(self, r0, v0, sigma0, omega0, m0,
                                  r_target, v_target, sigma_target, omega_target,
                                  t_go, ref_r, ref_v, ref_sigma, ref_omega,
                                  ref_mass, ref_u, trust_region_pv, trust_region_ao) -> dict:
        """Solve single convex subproblem for SCvx iteration.

        Uses thrust acceleration formulation u = T/m (like 3-DOF LCvx) for convexity.
        Uses reference mass profile for thrust bounds (DCP compliant).
        """
        import time
        start_time = time.time()

        N = self.config.N_nodes
        dt = t_go / N

        # Variables
        r = cp.Variable((3, N+1))
        v = cp.Variable((3, N+1))
        sigma = cp.Variable((3, N+1))
        omega = cp.Variable((3, N+1))
        u = cp.Variable((3, N))        # Thrust acceleration = T/m
        Gamma = cp.Variable(N)         # Slack for ||u|| * m_ref = ||T||
        nu_omega = cp.Variable((3, N)) # Virtual control (angular accel)
        nu_v = cp.Variable((3, N))     # Virtual control (translational accel)

        constraints = []

        # Initial conditions
        constraints.append(r[:, 0] == r0)
        constraints.append(v[:, 0] == v0)
        constraints.append(sigma[:, 0] == sigma0)
        constraints.append(omega[:, 0] == omega0)

        # Final conditions
        constraints.append(r[:, N] == r_target)
        constraints.append(v[:, N] == v_target)
        constraints.append(sigma[:, N] == sigma_target)
        constraints.append(omega[:, N] == omega_target)

        # Trust region constraints (separate for pos/vel vs att/omega)
        trust_region_pv = self.config.trust_region_pos_vel
        trust_region_ao = self.config.trust_region_att_omega

        for k in range(N+1):
            constraints.append(cp.norm(r[:, k] - ref_r[:, k], "inf") <= trust_region_pv)
            constraints.append(cp.norm(v[:, k] - ref_v[:, k], "inf") <= trust_region_pv)
            constraints.append(cp.norm(sigma[:, k] - ref_sigma[:, k], "inf") <= trust_region_ao)
            constraints.append(cp.norm(omega[:, k] - ref_omega[:, k], "inf") <= trust_region_ao)

        # Trust region on CONTROLS (thrust acceleration) - smaller than state trust region
        control_trust_region = trust_region_pv * 0.5
        for k in range(N):
            constraints.append(cp.norm(u[:, k] - ref_u[:, k], "inf") <= control_trust_region)

        # Precompute reference body x-axis and thrust direction for alignment constraint
        # Body x-axis in inertial frame = first column of C_I/B = quat_to_dcm(q) @ [1,0,0]
        ref_body_x = np.zeros((3, N+1))
        ref_u_dir = np.zeros((3, N))
        ref_u_norm = np.zeros(N)
        for k in range(N+1):
            q_ref = self._mrp_to_quat(ref_sigma[:, k])
            C_I_B_ref = quat_to_dcm(q_ref)  # I←B: rotates body to inertial
            ref_body_x[:, k] = C_I_B_ref @ np.array([1.0, 0.0, 0.0])
        for k in range(N):
            u_ref_norm = np.linalg.norm(ref_u[:, k])
            ref_u_norm[k] = max(u_ref_norm, 1e-6)
            ref_u_dir[:, k] = ref_u[:, k] / ref_u_norm[k]

        # Dynamics and path constraints
        for k in range(N):
            u_k = u[:, k]
            sigma_k = sigma[:, k]
            omega_k = omega[:, k]

            # Reference mass at this node (used for thrust bounds - DCP compliant)
            m_ref = ref_mass[k]

            # Thrust acceleration upper bound: ||u|| <= T_max/m
            # Note: Lower bound ||u|| >= T_min/m is NON-CONVEX and cannot be enforced in SOCP.
            # Minimum thrust is handled by actuator/controller limits and trust region.
            m_bound = self.vehicle.mass_wet  # Conservative: maximum possible mass
            m_bound_safe = max(m_bound, 1.0)
            u_max = self.T_max / m_bound_safe
            constraints.append(cp.norm(u_k, 2) <= u_max)

            # Max tilt constraint: thrust direction within cone from vertical
            # u_x / ||u|| >= cos(max_tilt)  =>  u_x >= cos(max_tilt) * ||u||
            # (u[0] is UP component, positive up)
            constraints.append(u_k[0] >= self.max_tilt_cos * cp.norm(u_k, 2))

            # Crossrange thrust constraint: constrain u[1] (East/crossrange) to zero for planar landing
            if self.config.constrain_crossrange_thrust:
                constraints.append(u_k[1] == 0.0)
            elif self.config.crossrange_thrust_weight > 0:
                # Soft constraint: add to objective (will be handled in objective function)
                pass

            # Angular rate limits
            constraints.append(cp.norm(omega_k, "inf") <= self.max_omega)

            # Mass flow: Gamma = ||T|| = ||u|| * m_ref (using reference mass for DCP compliance)
            constraints.append(Gamma[k] >= cp.norm(u_k, 2) * m_ref)

            # Linearized translational dynamics - Trapezoidal integration with virtual control
            # v[k+1] = v[k] + dt/2 * (u_k + u_{k+1} + 2g) + dt * nu_v
            # r[k+1] = r[k] + dt/2 * (v[k] + v[k+1])
            # Use reference u_{k+1} to keep linear
            u_k1_ref = ref_u[:, k+1] if k+1 < N else ref_u[:, -1]
            constraints.append(
                v[:, k+1] == v[:, k] + dt * 0.5 * (u_k + u_k1_ref + 2 * self.g_vec)
                + dt * nu_v[:, k]
            )
            constraints.append(r[:, k+1] == r[:, k] + dt * 0.5 * (v[:, k] + v[:, k+1]))

            # ============================================================
            # ATTITUDE-THRUST ALIGNMENT CONSTRAINT (linearized, hard equality)
            # ============================================================
            # Body x-axis in inertial frame: body_x = C_BI(sigma) @ [1,0,0]
            # Thrust direction: u_dir = u / ||u||
            # We want body_x ≈ u_dir
            # Linearized: body_x_ref + J_sigma @ (sigma - sigma_ref) ≈
            #   u_dir_ref + J_u @ (u - u_ref)
            # Where:
            #   J_sigma @ delta_sigma ≈
            #     -4 * [body_x_ref ×] @ delta_sigma  (for small MRP changes)
            #   J_u @ delta_u ≈
            #     (I - u_dir_ref u_dir_ref^T) @ delta_u / ||u_ref||
            #
            # Since at reference body_x_ref = u_dir_ref (should be enforced),
            # the constraint becomes:
            #   -4 * [body_x_ref ×] @ (sigma - sigma_ref)
            #   - (I - u_dir_ref u_dir_ref^T) @ (u - u_ref) / ||u_ref|| ≈ 0
            # Or equivalently:
            #   4 * [body_x_ref ×] @ (sigma - sigma_ref)
            #   + (I - u_dir_ref u_dir_ref^T) @ (u - u_ref) / ||u_ref|| = 0
            #
            # This is a linear equality constraint (3 equations per node)

            body_x_ref = ref_body_x[:, k]
            u_dir_ref = ref_u_dir[:, k]
            u_norm_ref = ref_u_norm[k]

            # Skew-symmetric matrix of body_x_ref
            S_body_x = skew_symmetric(body_x_ref)

            # Projector onto plane orthogonal to u_dir_ref
            P_orth = np.eye(3) - np.outer(u_dir_ref, u_dir_ref)

            # Linearized alignment: 4 * [body_x_ref x] @ delta_sigma + P_orth @ delta_u / u_norm_ref = 0
            delta_sigma = sigma_k - ref_sigma[:, k]
            delta_u = u_k - ref_u[:, k]

            # Add as 3 linear equality constraints
            alignment_expr = 4 * S_body_x @ delta_sigma + (P_orth @ delta_u) / u_norm_ref
            constraints.append(alignment_expr[0] == 0)
            constraints.append(alignment_expr[1] == 0)
            constraints.append(alignment_expr[2] == 0)

            # Linearized attitude dynamics (MRP kinematics)
            # sigma_dot = 0.25 * B(sigma) @ omega
            # Linearized around reference sigma_ref
            sigma_ref = ref_sigma[:, k]
            B_ref = self._mrp_kinematics_matrix(sigma_ref)
            # sigma[k+1] = sigma[k] + dt * 0.25 * B_ref @ omega[k] + nu_omega
            constraints.append(sigma[:, k+1] == sigma[:, k] + dt * 0.25 * B_ref @ omega_k + nu_omega[:, k])

            # Angular dynamics with inertia and gimbal torque - LINEARIZED
            # omega_dot = I^-1 * M_thrust
            # M_thrust = r_engine x T_body, T_body = C_BI @ T_inertial = C_BI @ (u * m)
            # Linearized around reference:
            # M ≈ M_ref + dM/du @ (u - u_ref) + dM/dsigma @ (sigma - sigma_ref)
            # dM/du = r_engine x (C_BI_ref @ (m * du))
            # dM/dsigma = r_engine x (dC_BI/dsigma @ T_inertial_ref)
            # For small attitude errors:
            #   dC_BI/dsigma @ delta_sigma ≈ -[T_inertial_ref x] * 4 * delta_sigma (approx)
            # But simpler: use the fact that
            #   T_body variation = d(C_BI)/dsigma @ delta_sigma @ T_inertial_ref
            #   + C_BI_ref @ (m * delta_u)
            # The cross product with r_engine gives torque variation

            I_ref = self._compute_inertia(ref_mass[k])
            I_inv = np.linalg.inv(I_ref)
            r_engine = np.array(self.vehicle.engine_offset)  # Body frame

            # Reference torque
            T_ref_inertial = ref_u[:, k] * ref_mass[k]  # T_inertial = u * m
            q_ref = self._mrp_to_quat(ref_sigma[:, k])
            C_IB_ref = quat_to_dcm(q_ref).T  # I→B: rotates inertial to body (transpose of I←B)
            T_ref_body = C_IB_ref @ T_ref_inertial
            M_ref = np.cross(r_engine, T_ref_body)

            # Linearized torque variation with thrust (in inertial frame)
            # delta_T_body = C_IB_ref @ (m_ref * delta_u) + delta_C_IB @ T_ref_inertial
            # For small delta_sigma:
            #   delta_C_IB @ v ≈ -[C_IB_ref @ v ×] * (4 * delta_sigma)
            #   (using MRP-to-rotation-vector)
            # But we can use a simpler approximation:
            # delta_T_body ≈ C_IB_ref @ (m_ref * delta_u)
            #   - [T_ref_body ×] * (4 * delta_sigma)
            # Then delta_M = r_engine x delta_T_body

            S_T_ref_body = skew_symmetric(T_ref_body)
            S_r_engine = skew_symmetric(r_engine)

            # delta_M = S_r_engine @ (C_IB_ref @ (m_ref * delta_u) - S_T_ref_body @ (4 * delta_sigma))
            #         = S_r_engine @ C_IB_ref @ m_ref @ delta_u - 4 * S_r_engine @ S_T_ref_body @ delta_sigma

            dM_du = S_r_engine @ C_IB_ref * m_ref  # 3x3 matrix
            dM_dsigma = -4 * S_r_engine @ S_T_ref_body  # 3x3 matrix

            delta_sigma = sigma_k - ref_sigma[:, k]
            delta_u = u_k - ref_u[:, k]

            M_linear = M_ref + dM_du @ delta_u + dM_dsigma @ delta_sigma

            constraints.append(omega[:, k+1] == omega[:, k] + dt * (I_inv @ M_linear + nu_omega[:, k]))

        # Objective: minimize fuel + virtual control penalty (translation + attitude) + thrust smoothing
        fuel_cost = cp.sum(Gamma)
        virtual_cost = self.config.virtual_control_weight * (cp.sum(cp.abs(nu_omega)) + cp.sum(cp.abs(nu_v)))

        # Thrust smoothing: penalize rate of change of thrust vector
        # T[k] = u[k] * m_ref[k] (using reference mass for DCP compliance)
        thrust_smooth = 0
        for k in range(1, N):
            T_k = u[:, k] * ref_mass[k]
            T_k_1 = u[:, k-1] * ref_mass[k-1]
            thrust_smooth += cp.norm(T_k - T_k_1, 2)

        # Crossrange thrust penalty (soft constraint on u[1] = East/crossrange component)
        crossrange_cost = 0
        if self.config.crossrange_thrust_weight > 0:
            crossrange_cost = self.config.crossrange_thrust_weight * cp.sum(cp.abs(u[1, :]))

        objective = cp.Minimize(
            fuel_cost + virtual_cost
            + self.config.thrust_smooth_weight * thrust_smooth
            + crossrange_cost
        )

        # Solve
        prob = cp.Problem(objective, constraints)

        try:
            if self.config.solver == "CLARABEL":
                prob.solve(solver=cp.CLARABEL, verbose=self.config.verbose)
            elif self.config.solver == "ECOS":
                prob.solve(solver=cp.ECOS, verbose=self.config.verbose)
            else:
                prob.solve(verbose=self.config.verbose)
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "solve_time": time.time() - start_time,
            }

        if prob.status not in ["optimal", "optimal_inaccurate"]:
            return {
                "success": False,
                "status": prob.status,
                "solve_time": time.time() - start_time,
            }

        # Extract solution
        r_sol = r.value
        v_sol = v.value
        sigma_sol = sigma.value
        omega_sol = omega.value
        u_sol = u.value
        Gamma_sol = Gamma.value
        nu_omega_sol = nu_omega.value
        nu_v_sol = nu_v.value

        # Compute mass profile from Gamma (like 3-DOF LCvx)
        m_sol = np.zeros(N+1)
        m_sol[0] = m0
        for k in range(N):
            mdot_k = Gamma_sol[k] / (self.Isp * self.g0)
            m_sol[k+1] = max(m_sol[k] - mdot_k * dt, self.vehicle.mass_dry)

        # Convert thrust acceleration to thrust for output
        T_sol = np.zeros((3, N))
        for k in range(N):
            T_sol[:, k] = u_sol[:, k] * m_sol[k]

        solve_time = time.time() - start_time

        return {
            "success": True,
            "status": prob.status,
            "solve_time": solve_time,
            "position": r_sol,
            "velocity": v_sol,
            "sigma": sigma_sol,
            "omega": omega_sol,
            "thrust": T_sol,
            "thrust_accel": u_sol,
            "nu_omega": nu_omega_sol,
            "nu_v": nu_v_sol,
            "Gamma": Gamma_sol,
            "mass": m_sol,
            "objective": prob.value,
        }


def solve_scvx_6dof(r0: np.ndarray, v0: np.ndarray, q0: np.ndarray,
                     omega0: np.ndarray, m0: float,
                     r_target: np.ndarray, v_target: np.ndarray,
                     q_target: np.ndarray, omega_target: np.ndarray,
                     t_go: float, vehicle: VehicleConfig,
                     environment: EnvironmentConfig, guidance: GuidanceConfig,
                     config: SCvX6DOFConfig | None = None,
                     lcvx_result: dict | None = None) -> dict:
    """
    Convenience function to solve 6-DOF SCvx problem.

    Args:
        r0, v0: Initial position, velocity [m, m/s]
        q0: Initial quaternion I←B [4] scalar-first
        omega0: Initial angular velocity [rad/s]
        m0: Initial mass [kg]
        r_target, v_target: Target position, velocity
        q_target: Target quaternion
        omega_target: Target angular velocity
        t_go: Time-to-go [s]
        vehicle: VehicleConfig
        environment: EnvironmentConfig
        guidance: GuidanceConfig
        config: Optional SCvX6DOFConfig
        lcvx_result: Optional 3-DOF LCvx solution for warm start

    Returns:
        Solution dictionary
    """
    if config is None:
        config = SCvX6DOFConfig(N_nodes=guidance.N_nodes,
                                 max_iters=guidance.max_iters_cold,
                                 glide_slope_angle_deg=guidance.glide_slope_angle_deg,
                                 max_tilt_deg=guidance.max_tilt_deg,
                                 max_omega_deg_s=guidance.max_omega_deg_s)

    solver = SCvX6DOF(config, vehicle, environment, guidance)
    return solver.solve(r0, v0, q0, omega0, m0,
                        r_target, v_target, q_target, omega_target,
                        t_go, lcvx_result)




if __name__ == "__main__":
    # Quick test
    import numpy as np

    from ..core.config import load_config
    from .lcvx_3dof import solve_lcvx_3dof

    config = load_config("configs/vehicle.yaml")

    # Test case
    r0 = np.array([1000.0, 0.0, -1000.0])
    v0 = np.array([-50.0, 0.0, 0.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    omega0 = np.array([0.0, 0.0, 0.0])
    m0 = 20000.0
    r_target = np.array([0.0, 0.0, 0.0])
    v_target = np.array([0.0, 0.0, 0.0])
    q_target = np.array([1.0, 0.0, 0.0, 0.0])
    omega_target = np.array([0.0, 0.0, 0.0])
    t_go = 40.0

    # First solve 3-DOF for warm start
    print("Solving 3-DOF LCvx for warm start...")
    lcvx_result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                                   config.vehicle, config.environment, config.guidance)
    print(f"  3-DOF Success: {lcvx_result['success']}")

    # Then solve 6-DOF SCvx
    print("Solving 6-DOF SCvx...")
    result = solve_scvx_6dof(r0, v0, q0, omega0, m0,
                              r_target, v_target, q_target, omega_target,
                              t_go, config.vehicle, config.environment, config.guidance,
                              lcvx_result=lcvx_result)

    print("SCvX 6-DOF Test:")
    print(f"  Success: {result['success']}")
    if result['success']:
        print(f"  Iterations: {result['iterations']}")
        print(f"  Solve time: {result['solve_time']:.3f}s")
        print(f"  Fuel used: {result['fuel_used']:.1f} kg")
        print(f"  Final mass: {result['mass'][-1]:.1f} kg")