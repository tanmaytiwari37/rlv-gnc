"""
3-DOF Lossless Convexification (LCvx) Guidance for Powered Descent

Implements the lossless convexification approach for Mars/rocket landing:
- Converts non-convex thrust constraints to convex form
- Uses SOCP (Second-Order Cone Programming) via CVXPY
- State: [r(3), v(3), log(mass)] - 7 states
- Control: thrust vector [3] - 3 controls

Reference: Acikmese & Ploen (2007), "Convex Programming Approach to Powered Descent Guidance"
"""

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from ..core.config import EnvironmentConfig, GuidanceConfig, VehicleConfig


@dataclass
class LCvX3DOFConfig:
    """Configuration for 3-DOF LCvx guidance."""
    N_nodes: int = 30              # Number of discretization nodes
    max_iters: int = 15            # Max solver iterations (for SCvx outer loop)
    trust_region_initial: float = 1.0
    trust_region_min: float = 0.01
    virtual_control_weight: float = 1e3
    glide_slope_angle_deg: float = 70.0  # From vertical
    max_tilt_deg: float = 30.0
    max_omega_deg_s: float = 20.0       # Max thrust vector rotation rate (deg/s)
    tilt_rate_max_deg_s: float = 8.0    # Max tilt rate for FOH rate constraint (deg/s)
    thrust_smooth_weight: float = 10.0   # Weight on thrust rate (total variation)
    solver: str = "CLARABEL"       # CLARABEL, ECOS, OSQP
    verbose: bool = False


class LCvX3DOF:
    """
    3-DOF Lossless Convexification Guidance Solver.

    Solves the powered descent problem using the lossless convexification
    approach (Acikmese & Ploen 2007) with First-Order Hold (FOH) discretization.

    The key insight: minimum-fuel problem with thrust bounds can be formulated
    as SOCP by:
    1. Change of variables: z = log(mass)
    2. Slack variable Gamma = ||T|| with Gamma >= ||T||
    3. Dynamics: v_dot = T/m + g -> we use the mass from z in dynamics
       This is non-convex, so we use a change of variables: u = T/m
       Then v_dot = u + g, and we have ||u|| = Gamma/m

    The proper LCvx uses the control variable u = T/m (thrust acceleration)
    and the constraint ||u|| = Gamma/m = Gamma * exp(-z)
    This is still non-convex, so we linearize around a reference trajectory
    (this is the SCvx approach).

    For pure LCvx (single solve), we use a simplified formulation:
    - Assume a nominal mass profile
    - Solve for thrust acceleration u
    - Then compute T = u * m

    FOH Discretization (trapezoidal rule for double integrator):
    v_{k+1} = v_k + dt/2 * (u_k + u_{k+1}) + g * dt
    r_{k+1} = r_k + dt * v_k + dt^2 * (u_k/3 + u_{k+1}/6) + dt^2/2 * g

    Thrust-direction rate constraint:
    ||u_{k+1} - u_k|| <= du_max
    where du_max = tan(tilt_rate_max * dt) * u_nom ≈ tilt_rate_max * dt * u_nom
    (for small angles, the angle between thrust directions ≈ ||d_{k+1} - d_k||)
    """

    def __init__(self, config: LCvX3DOFConfig, vehicle: VehicleConfig,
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

        # Max tilt constraint on thrust direction
        max_tilt_rad = np.radians(config.max_tilt_deg)
        self.max_tilt_cos = np.cos(max_tilt_rad)

        # Max thrust vector rotation rate (angular velocity of thrust direction)
        max_omega_rad = np.radians(config.max_omega_deg_s)
        self.max_omega = max_omega_rad

        # Glide slope constraint on position (from vertical, UEN: x=Up)
        # r_x >= tan(gamma) * sqrt(r_y^2 + r_z^2)
        glide_slope_rad = np.radians(config.glide_slope_angle_deg)
        self.glide_slope_tan = np.tan(glide_slope_rad)

        # FOH tilt rate constraint
        # max angle change per step = tilt_rate_max * dt
        # For small angles: ||u_{k+1} - u_k|| / ||u_nom|| <= tilt_rate_max * dt
        self.tilt_rate_max = np.radians(config.tilt_rate_max_deg_s)

    def solve(self, r0: np.ndarray, v0: np.ndarray, m0: float,
              r_target: np.ndarray, v_target: np.ndarray,
              t_go: float,
              u0: np.ndarray | None = None) -> dict:
        """
        Solve the 3-DOF LCvx problem using thrust acceleration formulation with FOH.

        Args:
            r0: Initial position [m] (UEN)
            v0: Initial velocity [m/s]
            m0: Initial mass [kg]
            r_target: Target position [m]
            v_target: Target velocity [m/s]
            t_go: Time-to-go [s]
            u0: Optional fixed thrust acceleration for the first control node [m/s^2, (3,)].
                When provided (e.g. the thrust acceleration currently commanded at re-plan
                time), the first node is pinned to it so the new reference starts from the
                current command and does not jump.

        Returns:
            Dictionary with solution: success, trajectory, controls, solve_time
        """
        import time
        start_time = time.time()

        N = self.config.N_nodes
        dt = t_go / N

        # Use a nominal mass profile for thrust bounds
        # Assume average thrust of ~30% max for initial guess
        T_avg_est = 0.3 * self.T_max
        mdot_est = T_avg_est / (self.Isp * self.g0)
        mass_profile = np.array([max(m0 - mdot_est * k * dt, self.vehicle.mass_dry) for k in range(N+1)])

        # Nominal thrust acceleration magnitude for rate constraint linearization
        # u_nom = T_nominal / m_nominal
        m_avg = np.mean(mass_profile)
        u_nom = 0.3 * self.T_max / m_avg

        # Max allowed change in u per step from tilt rate constraint
        # ||u_{k+1} - u_k|| <= u_nom * tan(tilt_rate_max * dt) ≈ u_nom * tilt_rate_max * dt
        du_max = u_nom * np.tan(self.tilt_rate_max * dt)

        # Variables
        r = cp.Variable((3, N+1))      # Position
        v = cp.Variable((3, N+1))      # Velocity
        u = cp.Variable((3, N))        # Thrust acceleration = T/m
        Gamma = cp.Variable(N)         # Slack for ||u||

        constraints = []

        # Initial conditions
        constraints.append(r[:, 0] == r0)
        constraints.append(v[:, 0] == v0)

        # Pin the first control node to the currently commanded thrust
        # acceleration (re-planning: keeps the reference continuous).
        if u0 is not None:
            constraints.append(u[:, 0] == np.asarray(u0, dtype=float).reshape(3))

        # Final conditions
        constraints.append(r[:, N] == r_target)
        constraints.append(v[:, N] == v_target)

        # Dynamics and path constraints
        for k in range(N):
            m_k = mass_profile[k]
            _ = mass_profile[k+1]
            u_k = u[:, k]

            # Thrust acceleration upper bound: ||u|| <= T_max/m
            # Note: Lower bound ||u|| >= T_min/m is NON-CONVEX and cannot be enforced in LCvX SOCP.
            # Minimum thrust is handled by 6-DOF SCvx (trust region) and controller/actuator limits.
            u_max = self.T_max / m_k

            constraints.append(cp.norm(u_k, 2) <= u_max)

            # Max tilt constraint: thrust direction within cone from vertical
            # u_x / ||u|| >= cos(max_tilt)  =>  u_x >= cos(max_tilt) * ||u||
            # (u[0] is UP component, positive up)
            constraints.append(u_k[0] >= self.max_tilt_cos * cp.norm(u_k, 2))

            # Glide slope constraint on position: r_x >= tan(gamma) * sqrt(r_y^2 + r_z^2)
            # (r[0] is UP/altitude, r[1:3] is horizontal/downrange)
            constraints.append(r[0, k] >= self.glide_slope_tan * cp.norm(r[1:3, k], 2))

            # Thrust vector rate constraint: ||u_{k+1} - u_k|| <= du_max
            if k < N - 1:
                constraints.append(cp.norm(u[:, k+1] - u[:, k], 2) <= du_max)

            # FOH Dynamics (trapezoidal rule for double integrator with gravity)
            # v_{k+1} = v_k + dt/2 * (u_k + u_{k+1}) + g * dt
            # r_{k+1} = r_k + dt * v_k + dt^2/2 * (u_k/3 + u_{k+1}/6) + dt^2/2 * g
            if k < N - 1:
                u_k1 = u[:, k+1]
                constraints.append(
                    v[:, k+1] == v[:, k] + dt/2 * (u_k + u_k1) + self.g_vec * dt
                )
                constraints.append(
                    r[:, k+1] == r[:, k] + dt * v[:, k]
                    + dt**2 * (u_k/3 + u_k1/6) + self.g_vec * dt**2/2
                )
            else:
                # Last step: no u_{N}, use zero-order hold (or could use u_{N-1})
                # For consistency with FOH, use u_k for the last interval
                constraints.append(v[:, k+1] == v[:, k] + dt * (u_k + self.g_vec))
                constraints.append(r[:, k+1] == r[:, k] + dt * v[:, k] + dt**2/2 * (u_k + self.g_vec))

            # Gamma for mass flow (optional, for fuel cost)
            constraints.append(Gamma[k] >= cp.norm(u_k, 2) * m_k)

        # Thrust smoothing: penalize rate of change of thrust magnitude
        # This discourages bang-off-bang solutions and produces flyable trajectories
        thrust_smooth = 0
        for k in range(1, N):
            thrust_smooth += cp.norm(u[:, k] * mass_profile[k] - u[:, k-1] * mass_profile[k-1], 2)

        # Objective: minimize fuel + thrust smoothing
        objective = cp.Minimize(cp.sum(Gamma) + self.config.thrust_smooth_weight * thrust_smooth)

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
        u_sol = u.value
        Gamma_sol = Gamma.value

        # Convert thrust acceleration to thrust
        T_sol = np.zeros((3, N))
        for k in range(N):
            T_sol[:, k] = u_sol[:, k] * mass_profile[k]

        # Compute mass profile from solution
        m_sol = np.zeros(N+1)
        m_sol[0] = m0
        for k in range(N):
            mdot_k = Gamma_sol[k] / (self.Isp * self.g0)
            m_sol[k+1] = max(m_sol[k] - mdot_k * dt, self.vehicle.mass_dry)

        solve_time = time.time() - start_time

        return {
            "success": True,
            "status": prob.status,
            "solve_time": solve_time,
            "time_nodes": np.linspace(0, t_go, N+1),
            "position": r_sol,
            "velocity": v_sol,
            "mass": m_sol,
            "thrust": T_sol,
            "thrust_mag": np.linalg.norm(T_sol, axis=0) if T_sol is not None else None,
            "thrust_accel": u_sol,
            "Gamma": Gamma_sol,
            "fuel_used": m0 - m_sol[-1],
            "objective": prob.value,
        }


def solve_lcvx_3dof(r0: np.ndarray, v0: np.ndarray, m0: float,
                     r_target: np.ndarray, v_target: np.ndarray,
                     t_go: float, vehicle: VehicleConfig,
                     environment: EnvironmentConfig, guidance: GuidanceConfig,
                     config: LCvX3DOFConfig | None = None,
                     u0: np.ndarray | None = None) -> dict:
    """
    Convenience function to solve 3-DOF LCvx problem.

    Args:
        r0: Initial position [m]
        v0: Initial velocity [m/s]
        m0: Initial mass [kg]
        r_target: Target position [m]
        v_target: Target velocity [m/s]
        t_go: Time-to-go [s]
        vehicle: VehicleConfig
        environment: EnvironmentConfig
        guidance: GuidanceConfig
        config: Optional LCvX3DOFConfig
        u0: Optional fixed thrust acceleration for the first control node [m/s^2, (3,)].

    Returns:
        Solution dictionary
    """
    if config is None:
        config = LCvX3DOFConfig(N_nodes=guidance.N_nodes,
                                 max_iters=guidance.max_iters_cold,
                                 glide_slope_angle_deg=guidance.glide_slope_angle_deg,
                                 max_tilt_deg=guidance.max_tilt_deg)

    solver = LCvX3DOF(config, vehicle, environment, guidance)
    return solver.solve(r0, v0, m0, r_target, v_target, t_go, u0=u0)


if __name__ == "__main__":
    # Quick test
    from ..core.config import load_config
    config = load_config("configs/vehicle.yaml")

    # Test case: 1000m altitude, 1000m downrange, descending at 50 m/s
    r0 = np.array([1000.0, 0.0, -1000.0])
    v0 = np.array([-50.0, 0.0, 0.0])
    m0 = 20000.0
    r_target = np.array([0.0, 0.0, 0.0])
    v_target = np.array([0.0, 0.0, 0.0])
    t_go = 30.0

    result = solve_lcvx_3dof(r0, v0, m0, r_target, v_target, t_go,
                              config.vehicle, config.environment, config.guidance)

    print("LCvX 3-DOF Test:")
    print(f"  Success: {result['success']}")
    if result['success']:
        print(f"  Solve time: {result['solve_time']:.3f}s")
        print(f"  Fuel used: {result['fuel_used']:.1f} kg")
        print(f"  Final mass: {result['mass'][-1]:.1f} kg")
        print(f"  Thrust profile shape: {result['thrust'].shape}")