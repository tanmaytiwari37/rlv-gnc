"""
Unified Landing Simulation Module

Provides a single simulation function used by both nominal and dispersion studies.
Contains the exact closed-loop simulation logic from step 10.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..control.cascade import CascadeConfig, CascadeController
from ..core.config import (
    Config,
)
from ..core.integrator import rk4_step_6dof
from ..core.quaternion import quat_error, quat_mul, quat_normalize, quat_to_dcm
from ..dynamics.actuators import create_actuators
from ..dynamics.atmosphere import create_atmosphere
from ..dynamics.rigid_body_6dof import (
    IDX_MASS,
    IDX_OMEGA,
    IDX_POS,
    IDX_QUAT,
    IDX_VEL,
    make_initial_state,
    rigid_body_ode,
)
from ..guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig
from ..guidance.replanner import GuidanceReplanner, ReplanConfig
from ..guidance.trajectory import Trajectory
from ..navigation.mekf15 import create_mekf15
from ..navigation.sensors import SensorSuite


@dataclass
class SimulationResult:
    """Result of a landing simulation."""
    contact_time: float
    v_vert: float
    v_horiz: float
    horiz_err: float
    tilt: float
    max_gimbal: float
    passed: bool
    table: list[dict[str, Any]]
    lcvx_status: str
    lcvx_tf: float
    lcvx_fuel: float
    detailed_log: list[dict[str, Any]] | None = None
    truth_log: dict[str, Any] | None = None
    # Nav estimation log (when nav="mekf"): t, r_true, v_true, q_true, r_est, v_est, q_est,
    # b_a_est, b_g_est, P_diag at control rate (50 Hz)
    nav_log: dict[str, Any] | None = None
    # MEKF position error at touchdown (m) - norm of r_true - r_est at final time
    nav_pos_err: float = 0.0
    # Reference trajectory log at 10 Hz: t, r_I, v_I, q_IB, thrust, gimbal, mass
    ref_log: dict[str, Any] | None = None
    # Control log at 10 Hz: t, throttle_cmd, thrust_kN, gimbal_deg, tilt_cmd, tilt_act, mode
    control_log: dict[str, Any] | None = None
    # Touchdown verdict with failed criteria
    verdict: dict[str, Any] | None = None
    # Closed-loop re-planning (replan_period): number of replans, failures, max solve time [s]
    replan_count: int = 0
    replan_failures: int = 0
    replan_max_solve_time: float = 0.0


def simulate_landing(
    cfg: Config,
    x0: np.ndarray | None = None,
    seed: int | None = None,
    log_detail: bool = False,
    truth_log: bool = False,
    truth_log_hz: float = 100.0,
    dispersions: dict[str, float] | None = None,
    atmosphere_dispersions: dict[str, float] | None = None,
    vehicle_dispersions: dict[str, float] | None = None,
    nav: str = "truth",  # "truth" or "mekf"
    gnss_outage: tuple[float, float] | None = None,  # (start_time, end_time) no GNSS updates
    thrust_drop: tuple[float, float] | None = None,  # (start_time, factor) plant thrust x factor
    replan_period: float | None = None,  # LCvx re-plan period [s] from MEKF estimate (None = disabled)
    t_go: float = 42.0,  # LCvX time-to-go for the initial solve (s)
    verbose: bool = True,  # Print controller gains (disable for Monte Carlo workers)
) -> SimulationResult:
    """
    Run closed-loop 6-DOF landing simulation tracking LCvX 3-DOF reference.

    This function contains the exact logic from step_10_controller_on_lcvx.py.

    Args:
        cfg: Full configuration object
        x0: Optional initial state (14 elements). If None, uses nominal from config.
        seed: Random seed for reproducibility
        log_detail: Whether to log detailed control-step data for diagnostic window
        truth_log: Whether to log truth data (t, r_I, v_I, q, ω_B, a_I, mass)
        truth_log_hz: Truth logging rate in Hz (default 100)
        dispersions: Optional state dispersions dict
            (pos_std, vel_std, att_std_deg, mass_std_kg, omega_std_deg_s)
        atmosphere_dispersions: Optional atmosphere dispersions dict (rho_rel_std, wind_std)
        vehicle_dispersions: Optional vehicle dispersions dict (thrust_rel_std, isp_rel_std, inertia_rel_std)
        nav: Navigation source for controller - "truth" (true state) or "mekf" (estimated state)
        gnss_outage: Optional (start_time, end_time) tuple. No GNSS updates in this window (IMU + radar only).
        thrust_drop: Optional (start_time, factor) tuple. Plant thrust multiplied by factor from start_time,
                     NOT known to controller or filter.

    Returns:
        SimulationResult with touchdown metrics, 1 Hz log table, and optionally truth log and nav log
    """
    if seed is not None:
        np.random.seed(seed)

    vehicle = cfg.vehicle
    env = cfg.environment
    control_cfg = cfg.control
    sim_cfg = cfg.sim
    guidance_cfg = cfg.guidance

    # --- 1. LCvX 3-DOF trajectory ---
    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=100, max_iters=guidance_cfg.max_iters_cold,
        trust_region_initial=guidance_cfg.trust_region_initial,
        trust_region_min=guidance_cfg.trust_region_min,
        virtual_control_weight=guidance_cfg.virtual_control_weight,
        glide_slope_angle_deg=guidance_cfg.glide_slope_angle_deg,
        max_tilt_deg=guidance_cfg.max_tilt_deg,
        max_omega_deg_s=guidance_cfg.max_omega_deg_s,
        solver="CLARABEL", verbose=False
    )

    # Use nominal or dispersed initial conditions
    if x0 is not None:
        r0 = x0[IDX_POS].copy()
        v0 = x0[IDX_VEL].copy()
        m0 = x0[IDX_MASS]
    else:
        r0 = np.array([sim_cfg.init_altitude, 0.0, sim_cfg.init_downrange])
        v0 = np.array(sim_cfg.init_velocity)
        m0 = vehicle.mass_wet

    # Terminal gate: h_gate = 10 m, v_td = 0.75 m/s down
    # UEN: x=Up, so r_tgt = [10, 0, 0], v_tgt = [-0.75, 0, 0]
    r_tgt = np.array([10.0, 0.0, 0.0])
    v_tgt = np.array([-0.75, 0.0, 0.0])

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, guidance_cfg)
    lcvx_res = lcvx.solve(r0, v0, m0, r_tgt, v_tgt, t_go)

    if not lcvx_res.get("success", False):
        return SimulationResult(
            contact_time=0.0, v_vert=0.0, v_horiz=0.0, horiz_err=0.0,
            tilt=0.0, max_gimbal=0.0, passed=False, table=[],
            lcvx_status=lcvx_res.get("status", "failed"), lcvx_tf=0.0, lcvx_fuel=0.0
        )

    tn = lcvx_res['time_nodes']
    _ = lcvx_res['position']
    _ = lcvx_res['velocity']
    _ = lcvx_res['mass']

    # --- 2. Build 6-DOF reference using Trajectory.from_lcvx_solution() ---
    ref = Trajectory.from_lcvx_solution(lcvx_res)

    # --- 3. CascadeController with derived gains ---
    # omega_outer=0.1 for stable triple-pole gains (Kp=0.03, Kv=0.3, Ki=0.001)
    # omega_outer=0.15 was tested but had worse dispersion (13.3% vs 96.7% pass rate)
    # Linear analysis: 0.10 -> -0.069, 0.15 -> -0.068, 0.20 -> -0.002 (near-unstable), 0.25 -> +0.052
    cascade_cfg = CascadeConfig(
        omega_outer=0.1,
        omega_inner=0.7, zeta_inner=0.8,
        control_rate=control_cfg.control_rate,
        gimbal_rate_max_deg_s=vehicle.gimbal_rate_max_deg_s,
        max_tilt_deg=30.0,  # Increased from 15° to 30° for terminal gate tracking
        terminal_altitude=10.0,  # h_gate = 10 m
        v_td=-0.75,              # v_td = 0.75 m/s down
        k_v=1.0,
        k_iv=0.25,
        verbose=verbose
    )
    ctrl = CascadeController(cascade_cfg, vehicle, control_cfg, sim_cfg)
    ctrl.set_reference_trajectory(ref)

    # --- Optional closed-loop re-planning (T13) ---
    replan_enabled = replan_period is not None
    replanner = None
    next_replan_t = 0.0
    replan_count = 0
    replan_failures = 0
    replan_max_solve_time = 0.0
    if replan_enabled:
        replanner = GuidanceReplanner(
            ReplanConfig(t_f_original=float(tn[-1])),
            vehicle, env, guidance_cfg,
        )
        next_replan_t = replan_period

    # --- MEKF Navigation Setup (when nav="mekf") ---
    mekf = None
    sensor_suite = None
    mekf_state = None
    prev_imu_meas = None  # IMU measurement from previous step (for predict)

    # Nav estimation log (at control rate, 50 Hz)
    nav_log_t = []
    nav_log_r_true = []
    nav_log_v_true = []
    nav_log_q_true = []
    nav_log_r_est = []
    nav_log_v_est = []
    nav_log_q_est = []
    nav_log_b_a_est = []
    nav_log_b_g_est = []
    nav_log_P_diag = []

    # --- 4. Closed-loop simulation ---
    # Initial attitude from reference trajectory at t=0
    rp0 = ref.interpolate(0.0)
    init_q = rp0.q_IB
    init_pitch = np.degrees(2.0 * init_q[2])
    init_yaw = np.degrees(2.0 * init_q[1])

    if x0 is None:
        x = make_initial_state(sim_cfg.init_altitude, sim_cfg.init_downrange,
            np.array(sim_cfg.init_velocity), (0., init_pitch, init_yaw), (0.,0.,0.), vehicle.mass_wet)
    else:
        x = x0.copy()

    dt_p = sim_cfg.dt_plant
    dt_c = sim_cfg.dt_control
    atm = create_atmosphere(env)
    act = create_actuators(vehicle)

    # Initial thrust from reference trajectory at t=0
    th_mag_0 = ref.thrust[0]
    act.reset(thrust_init=th_mag_0, gimbal_init=np.zeros(3))

    # Logging at 1 Hz
    log_t = []
    log_perr = []
    log_verr = []
    log_tilt_ref = []
    log_tilt_cmd = []
    log_tilt_act = []
    log_gimbal = []
    log_thrust = []
    log_Knorm = []
    log_dq0_sign = []
    log_sat = []

    # Detailed logging at every control step for t in [8.5, 10.5]
    detailed_log = []
    t = 0.0
    t_cmd = dt_c
    t_log = 0.0

    # Reference trajectory log at 10 Hz (sample from 50 Hz dense trajectory)
    ref_log_t = []
    ref_log_r = []
    ref_log_v = []
    ref_log_q = []
    ref_log_thrust = []
    ref_log_gimbal = []
    ref_log_mass = []
    next_ref_log_t = 0.1  # Start at 0.1s (10 Hz)

    # Control log at 10 Hz (sample every 5th control step)
    ctrl_log_t = []
    ctrl_log_throttle = []
    ctrl_log_thrust_kN = []
    ctrl_log_gimbal_deg = []
    ctrl_log_gimbal_act_deg = []
    ctrl_log_gimbal_rate_deg_s = []
    ctrl_log_tilt_ref = []
    ctrl_log_tilt_cmd = []
    ctrl_log_tilt_act = []
    ctrl_log_mode = []
    ctrl_step_count = 0

    # Proper normalized thrust command
    th_cmd = (th_mag_0 - vehicle.thrust_min) / (vehicle.thrust_max - vehicle.thrust_min)
    gim_cmd = np.zeros(3)

    # Track previous omega for omega_dot_meas
    omega_prev = x[IDX_OMEGA].copy()
    # Track previous gimbal actual for gimbal rate
    prev_gim_act = None

    # --- MEKF Navigation Setup (when nav="mekf") ---
    if nav == "mekf":
        # Initialize SensorSuite with sensor config
        sensor_suite = SensorSuite(cfg.sensors, seed=seed)

        # Initialize MEKF with truth + error drawn from P0 (same as Step 11)
        mekf = create_mekf15(cfg.sensors)
        rng = np.random.default_rng(seed + 1000)
        P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
        dx0 = rng.multivariate_normal(np.zeros(15), P0)  # dx0 = x_true - x_est

        # True state at t=0
        r_t = x[IDX_POS].copy()
        v_t = x[IDX_VEL].copy()
        q_t = x[IDX_QUAT].copy()
        omega_t = x[IDX_OMEGA].copy()

        # Generate first IMU measurement at t=0 to get initial true biases
        C_IB = quat_to_dcm(q_t)
        C_BI = C_IB.T
        gravity_I = np.array([-9.81, 0.0, 0.0])
        # Initial acceleration (will be updated after first plant step)
        true_accel_B = C_BI @ np.array([0.0, 0.0, 0.0])

        # Generate initial IMU measurement at t=0
        imu_meas_0 = sensor_suite.step_imu(0.0, true_accel_B, omega_t, gravity_I, C_IB)
        if imu_meas_0 is None:
            # Force first measurement
            sensor_suite._next_imu_t = 0.0
            imu_meas_0 = sensor_suite.step_imu(0.0, true_accel_B, omega_t, gravity_I, C_IB)

        ba_t, bg_t = sensor_suite.get_biases()

        # Initial quaternion error
        dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
        dq_conj = np.array([dq[0], -dq[1], -dq[2], -dq[3]])
        q0 = quat_normalize(quat_mul(q_t, dq_conj))  # so that q_true = q_est ⊗ dq

        mekf_state = mekf.initialize(r_t - dx0[0:3], v_t - dx0[3:6], q0, P0=P0.copy(),
                                    b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])
        prev_imu_meas = imu_meas_0

    # Apply atmosphere dispersions if provided
    rho_scale = 1.0
    wind_scale = np.zeros(3)
    if atmosphere_dispersions:
        rho_scale = 1.0 + np.random.normal(0, atmosphere_dispersions.get("rho_rel_std", 0.0))
        wind_scale = np.random.normal(0, atmosphere_dispersions.get("wind_std", 0.0), 3)

    # Apply vehicle dispersions if provided
    thrust_scale = 1.0
    _isp_scale = 1.0
    _inertia_scale = 1.0
    if vehicle_dispersions:
        thrust_scale = 1.0 + np.random.normal(0, vehicle_dispersions.get("thrust_rel_std", 0.0))
        _isp_scale = 1.0 + np.random.normal(0, vehicle_dispersions.get("isp_rel_std", 0.0))
        _inertia_scale = 1.0 + np.random.normal(0, vehicle_dispersions.get("inertia_rel_std", 0.0))

    # Failure case parameters
    gnss_outage_start = gnss_outage[0] if gnss_outage else None
    gnss_outage_end = gnss_outage[1] if gnss_outage else None
    thrust_drop_start = thrust_drop[0] if thrust_drop else None
    thrust_drop_factor = thrust_drop[1] if thrust_drop else 1.0

    max_tilt_act = 0.0
    final_pos = None
    final_vel = None

    # Truth logging at specified rate
    dt_truth = 1.0 / truth_log_hz
    truth_log_t = []
    truth_log_r_I = []
    truth_log_v_I = []
    truth_log_q = []
    truth_log_omega_B = []
    truth_log_a_I = []
    truth_log_mass = []
    next_truth_t = dt_truth  # Start logging at first truth_log interval, not at t=0
    first_log = True

    while t < 90.0 and x[IDX_POS][0] > 0.0:
        # Plant
        th_act, gim_act = act.step(th_cmd, gim_cmd, dt_p)
        alt = max(x[IDX_POS][0], 0.0)
        rho = atm.get_density(alt) * rho_scale
        wind = atm.get_wind(alt) + wind_scale
        u = np.array([th_cmd, gim_cmd[0], gim_cmd[1], gim_cmd[2]])

        # Apply thrust dispersion
        th_act_dispersed = th_act * thrust_scale

        # Apply thrust_drop failure case: multiply plant thrust by factor from start_time
        # This is NOT known to controller or filter
        if thrust_drop_start is not None and t >= thrust_drop_start:
            th_act_dispersed = th_act_dispersed * thrust_drop_factor

        x = rk4_step_6dof(rigid_body_ode, x, u, dt_p, t=t,
                          vehicle=vehicle, env=env, atmosphere_rho=rho,
                          wind_vel=wind, thrust_actual=th_act_dispersed, gimbal_actual=gim_act)
        t += dt_p

        # --- MEKF Navigation (when nav="mekf") ---
        if nav == "mekf" and mekf is not None and mekf_state is not None:
            # Get current true state for sensor generation
            r_true = x[IDX_POS].copy()
            v_true = x[IDX_VEL].copy()
            q_true = x[IDX_QUAT].copy()
            omega_true = x[IDX_OMEGA].copy()

            # True acceleration in body frame for IMU
            # Compute from ODE (same as truth log)
            u_for_ode = np.array([th_cmd, gim_cmd[0], gim_cmd[1], gim_cmd[2]])
            xdot = rigid_body_ode(x, u_for_ode, t, vehicle, env, rho, wind,
                                  th_act_dispersed, gim_act)
            a_I_true = xdot[IDX_VEL].copy()

            C_IB = quat_to_dcm(q_true)
            C_BI = C_IB.T
            gravity_I = np.array([-9.81, 0.0, 0.0])
            true_accel_B = C_BI @ a_I_true

            # Generate IMU measurement at t_k
            imu_meas = sensor_suite.step_imu(t, true_accel_B, omega_true, gravity_I, C_IB)

            # Predict MEKF from t_{k-1} to t_k using IMU sample from START of interval (prev_imu_meas)
            if prev_imu_meas is not None:
                dt_imu = t - prev_imu_meas.t
                mekf_state = mekf.predict(mekf_state, prev_imu_meas.accel, prev_imu_meas.gyro, dt_imu)

            # Generate GNSS measurement at t_k (skip during GNSS outage)
            in_gnss_outage = (
                gnss_outage_start is not None
                and gnss_outage_end is not None
                and t >= gnss_outage_start
                and t < gnss_outage_end
            )
            if not in_gnss_outage:
                gnss_meas = sensor_suite.step_gnss(t, r_true, v_true)
                if gnss_meas is not None:
                    mekf_state = mekf.update_gnss_pos(mekf_state, gnss_meas.pos)
                    mekf_state = mekf.update_gnss_vel(mekf_state, gnss_meas.vel)
            else:
                # Still need to advance the GNSS sensor time counter even during outage
                # so that measurements resume at correct times after outage
                if t + 1e-12 >= sensor_suite._next_gnss_t:
                    sensor_suite._next_gnss_t += sensor_suite.dt_gnss

            # Generate Radar measurement at t_k
            radar_meas = sensor_suite.step_radar(t, r_true, C_IB)
            if radar_meas is not None:
                mekf_state = mekf.update_radar(mekf_state, radar_meas.altitude)

            # Update prev_imu_meas for next step
            if imu_meas is not None:
                prev_imu_meas = imu_meas

        # Truth logging at specified Hz - log when we cross the next nav time
        if truth_log:
            # Use if instead of while to log exactly once per truth interval
            # when dt_truth == dt_p (both 0.002s at 500Hz)
            if t >= next_truth_t - dt_p/2:
                # Compute current acceleration by calling ODE
                u_for_ode = np.array([th_cmd, gim_cmd[0], gim_cmd[1], gim_cmd[2]])
                xdot = rigid_body_ode(x, u_for_ode, t, vehicle, env, rho, wind,
                                      th_act_dispersed, gim_act)
                a_I = xdot[IDX_VEL].copy()
                if not first_log or t > 0.0:
                    truth_log_t.append(t)
                    truth_log_r_I.append(x[IDX_POS].copy())
                    truth_log_v_I.append(x[IDX_VEL].copy())
                    truth_log_q.append(x[IDX_QUAT].copy())
                    truth_log_omega_B.append(x[IDX_OMEGA].copy())
                    truth_log_a_I.append(a_I)
                    truth_log_mass.append(x[IDX_MASS])
                    first_log = False
                next_truth_t += dt_truth

        # Control
        if t >= t_cmd - dt_p/2:
            rp = ref.interpolate(t)

            # Use MEKF estimate for controller when nav="mekf"
            if nav == "mekf" and mekf_state is not None:
                # Estimated omega = measured gyro - estimated gyro bias
                # We need the current gyro measurement (at t_k)
                # Since we just updated MEKF with imu_meas at t_k, we can use that
                # But if no IMU at this exact t (shouldn't happen at 500Hz), use prev
                if imu_meas is not None:
                    gyro_meas = imu_meas.gyro
                elif prev_imu_meas is not None:
                    gyro_meas = prev_imu_meas.gyro
                else:
                    gyro_meas = np.zeros(3)
                omega_hat = gyro_meas - mekf_state.b_g

                # Controller uses estimated state (14 elements with mass)
                ctrl_state = np.zeros(14)
                ctrl_state[IDX_POS] = mekf_state.r_I
                ctrl_state[IDX_VEL] = mekf_state.v_I
                ctrl_state[IDX_QUAT] = mekf_state.q_IB
                ctrl_state[IDX_OMEGA] = omega_hat
                ctrl_state[IDX_MASS] = x[IDX_MASS]  # True mass (or could estimate)

                # Pass estimated state for both args
                th_cmd, gim_cmd = ctrl.compute_control(ctrl_state, t, ctrl_state)
            else:
                th_cmd, gim_cmd = ctrl.compute_control(x, t, x)

            th_cmd = np.clip(th_cmd, 0.0, 1.0)
            t_cmd += dt_c

            # Commanded thrust acceleration (inertial, m/s^2) at this control step:
            # T_cmd = thrust magnitude from the normalized throttle command along the
            # current thrust direction (body x + gimbal deflections), rotated to
            # inertial and divided by mass. Used to pin the first LCvx node at a
            # re-plan so the reference does not jump (T17: smooth replanning).
            q_cmd = mekf_state.q_IB if mekf_state is not None else x[IDX_QUAT]
            C_IB_cmd = quat_to_dcm(q_cmd)
            T_cmd = vehicle.thrust_min + th_cmd * (vehicle.thrust_max - vehicle.thrust_min)
            T_B_cmd = np.array([T_cmd, T_cmd * gim_cmd[0], T_cmd * gim_cmd[1]])
            u_cmd_now = (C_IB_cmd @ T_B_cmd) / float(x[IDX_MASS])

            # --- Closed-loop re-plan from the MEKF estimate (T13/T17) ---
            # Re-plan until t_f - 10 s (was t_f - 8 s): keep a 10 s buffer to the
            # gate so the final approach is never re-planned.
            if (replan_enabled and replanner is not None and mekf_state is not None
                    and t >= next_replan_t and t <= float(tn[-1]) - 10.0):
                out = replanner.replan(
                    mekf_state.r_I, mekf_state.v_I, float(x[IDX_MASS]), t,
                    u0_cmd=u_cmd_now,
                )
                replan_count += 1
                replan_max_solve_time = max(replan_max_solve_time, float(out["solve_time"]))
                if out["success"] and out["trajectory"] is not None:
                    new_ref = out["trajectory"]
                    # Shift the relative re-planned trajectory to the absolute time base
                    shifted_ref = Trajectory(
                        time=new_ref.time + t,
                        position=new_ref.position,
                        velocity=new_ref.velocity,
                        quaternion=new_ref.quaternion,
                        omega=new_ref.omega,
                        thrust=new_ref.thrust,
                        gimbal=new_ref.gimbal,
                        mass=new_ref.mass,
                        t_f=t + float(new_ref.t_f),
                    )
                    ctrl.set_reference_trajectory(shifted_ref)
                    # T17: do NOT reset the outer-loop integrators at a re-plan —
                    # the commanded thrust is pinned as the first LCvx node, so the
                    # reference is continuous and the integrators stay valid.
                    ref = shifted_ref
                else:
                    replan_failures += 1
                next_replan_t += replan_period

            # Nav estimation logging at control rate (50 Hz)
            if nav == "mekf" and mekf_state is not None:
                nav_log_t.append(t)
                nav_log_r_true.append(x[IDX_POS].copy())
                nav_log_v_true.append(x[IDX_VEL].copy())
                nav_log_q_true.append(x[IDX_QUAT].copy())
                nav_log_r_est.append(mekf_state.r_I.copy())
                nav_log_v_est.append(mekf_state.v_I.copy())
                nav_log_q_est.append(mekf_state.q_IB.copy())
                nav_log_b_a_est.append(mekf_state.b_a.copy())
                nav_log_b_g_est.append(mekf_state.b_g.copy())
                nav_log_P_diag.append(np.diag(mekf_state.P).copy())

            # Reference trajectory logging at 10 Hz (sample from 50 Hz)
            if t >= next_ref_log_t - dt_c/2:
                rp = ref.interpolate(t)
                ref_log_t.append(t)
                ref_log_r.append(rp.r_I.copy())
                ref_log_v.append(rp.v_I.copy())
                ref_log_q.append(rp.q_IB.copy())
                ref_log_thrust.append(rp.thrust)
                ref_log_gimbal.append(rp.gimbal.copy())
                ref_log_mass.append(rp.mass)
                next_ref_log_t += 0.1

            # Control logging at 10 Hz (every 5th control step)
            ctrl_step_count += 1
            if ctrl_step_count % 5 == 0:
                # Determine mode
                mode = "MEKF" if nav == "mekf" else "TRUTH"
                if hasattr(ctrl, 'terminal_phase') and ctrl.terminal_phase:
                    mode += "-TERMINAL"
                elif t >= ref.t_f:
                    mode += "-POST-GATE"

                # tilt_cmd and tilt_act
                q_curr = x[IDX_QUAT]
                q_ref_now = rp.q_IB
                if ctrl.last_q_des is not None:
                    C_cmd = quat_to_dcm(ctrl.last_q_des)
                    d_cmd = C_cmd[:, 0]
                    tilt_cmd_val = np.degrees(np.arccos(np.clip(d_cmd[0], -1, 1)))
                else:
                    C_ref = quat_to_dcm(q_ref_now)
                    d_ref = C_ref[:, 0]
                    tilt_cmd_val = np.degrees(np.arccos(np.clip(d_ref[0], -1, 1)))
                C_act = quat_to_dcm(q_curr)
                d_act = C_act[:, 0]
                tilt_act_val = np.degrees(np.arccos(np.clip(d_act[0], -1, 1)))

                ctrl_log_t.append(t)
                # tilt_ref = tilt of the reference trajectory at this time
                C_ref = quat_to_dcm(rp.q_IB)
                d_ref = C_ref[:, 0]
                tilt_ref_val = np.degrees(np.arccos(np.clip(d_ref[0], -1, 1)))
                ctrl_log_throttle.append(th_cmd)
                ctrl_log_thrust_kN.append(th_act / 1000.0)
                ctrl_log_gimbal_deg.append(np.degrees(gim_cmd).copy())
                # Gimbal actual (actuator output) and rate (read-only exposure for diagnostics)
                gim_act_deg = np.degrees(gim_act)
                ctrl_log_gimbal_act_deg.append(gim_act_deg.copy())
                if prev_gim_act is not None:
                    gimbal_rate = np.degrees((gim_act - prev_gim_act) / dt_c)
                else:
                    gimbal_rate = np.zeros(3)
                ctrl_log_gimbal_rate_deg_s.append(gimbal_rate.copy())
                prev_gim_act = gim_act.copy()
                ctrl_log_tilt_ref.append(tilt_ref_val)
                ctrl_log_tilt_cmd.append(tilt_cmd_val)
                ctrl_log_tilt_act.append(tilt_act_val)
                ctrl_log_mode.append(mode)

            # Detailed logging at control rate for diagnostic window
            if log_detail and 8.5 <= t <= 10.5:
                q_curr = x[IDX_QUAT]
                omega_curr = x[IDX_OMEGA]
                q_ref_now = rp.q_IB
                omega_des = rp.omega_B

                C_ref = quat_to_dcm(q_ref_now)
                d_ref = C_ref[:, 0]
                tilt_ref = np.degrees(np.arccos(np.clip(d_ref[0], -1, 1)))

                if ctrl.last_q_des is not None:
                    C_cmd = quat_to_dcm(ctrl.last_q_des)
                    d_cmd = C_cmd[:, 0]
                    tilt_cmd = np.degrees(np.arccos(np.clip(d_cmd[0], -1, 1)))
                else:
                    tilt_cmd = tilt_ref

                C_act = quat_to_dcm(q_curr)
                d_act = C_act[:, 0]
                tilt_act = np.degrees(np.arccos(np.clip(d_act[0], -1, 1)))

                # Attitude error body
                q_curr_conj = np.array([q_curr[0], -q_curr[1], -q_curr[2], -q_curr[3]])
                q_des = ctrl.last_q_des
                if q_des is not None:
                    w1, x1, y1, z1 = q_curr_conj
                    w2, x2, y2, z2 = q_des
                    q_err = np.array([
                        w1*w2 - x1*x2 - y1*y2 - z1*z2,
                        w1*x2 + x1*w2 + y1*z2 - z1*y2,
                        w1*y2 - x1*z2 + y1*w2 + z1*x2,
                        w1*z2 + x1*y2 - y1*x2 + z1*w2
                    ])
                    if q_err[0] >= 0:
                        att_err_body = 2.0 * q_err[1:]
                    else:
                        att_err_body = -2.0 * q_err[1:]
                else:
                    att_err_body = np.zeros(3)

                # omega_err_body = omega_des - omega_curr (unused)

                # Gimbal terms (effective gains computed per-call in controller)
                from ..dynamics.rigid_body_6dof import compute_inertia
                mass_curr = x[IDX_MASS]
                J = compute_inertia(mass_curr, vehicle.mass_wet, vehicle.mass_dry,
                                    np.array(vehicle.inertia_wet), np.array(vehicle.inertia_dry))
                moment_arm = -vehicle.engine_offset[0]
                thrust_mag_des = rp.thrust
                thrust_mag_des = np.clip(thrust_mag_des, vehicle.thrust_min, vehicle.thrust_max)
                T_cmd = thrust_mag_des
                a_eff_pitch = moment_arm * T_cmd / J[1]
                Kp_eff = 0.7**2 / a_eff_pitch
                Kd_eff = 2.0 * 0.8 * 0.7 / a_eff_pitch

                pitch_err_deg = np.degrees(att_err_body[1])
                _yaw_err_deg = np.degrees(att_err_body[2])
                Kp_term = Kp_eff * pitch_err_deg
                Kd_term = -Kd_eff * omega_curr[1] * (180/np.pi)

                gim_act_y_deg = np.degrees(gim_act[1])
                th_act_kN = th_act / 1000.0
                omega_dot_meas = (omega_curr[1] - omega_prev[1]) / dt_c * (180/np.pi)
                omega_dot_pred = moment_arm * th_act * gim_act[1] / J[1] * (180/np.pi)

                detailed_log.append({
                    't': t,
                    'tilt_ref': tilt_ref,
                    'tilt_cmd': tilt_cmd,
                    'tilt_act': tilt_act,
                    'omega_des_y': np.degrees(omega_des[1]),
                    'omega_curr_y': np.degrees(omega_curr[1]),
                    'pitch_err_deg': pitch_err_deg,
                    'Kp_term': Kp_term,
                    'Kd_term': Kd_term,
                    'gimbal_y_deg': np.degrees(gim_cmd[1]),
                    'gim_act_y_deg': gim_act_y_deg,
                    'th_act_kN': th_act_kN,
                    'omega_dot_meas': omega_dot_meas,
                    'omega_dot_pred': omega_dot_pred,
                })

                # Update previous omega for next control step
                omega_prev = omega_curr.copy()

        # Log at 1 Hz
        if t >= t_log - dt_p/2:
            rp = ref.interpolate(t)
            r_err = np.linalg.norm(x[IDX_POS] - rp.r_I)
            v_err = np.linalg.norm(x[IDX_VEL] - rp.v_I)
            q_curr = x[IDX_QUAT]
            q_ref_now = rp.q_IB

            # tilt_ref = tilt of reference trajectory q_ref
            C_ref = quat_to_dcm(q_ref_now)
            d_ref = C_ref[:, 0]
            tilt_ref = np.degrees(np.arccos(np.clip(d_ref[0], -1, 1)))

            # tilt_cmd = tilt of controller's q_des (with outer loop corrections)
            if ctrl.last_q_des is not None:
                C_cmd = quat_to_dcm(ctrl.last_q_des)
                d_cmd = C_cmd[:, 0]
                tilt_cmd = np.degrees(np.arccos(np.clip(d_cmd[0], -1, 1)))
            else:
                tilt_cmd = tilt_ref

            # tilt_act = actual vehicle tilt
            C_act = quat_to_dcm(q_curr)
            d_act = C_act[:, 0]
            tilt_act = np.degrees(np.arccos(np.clip(d_act[0], -1, 1)))
            max_tilt_act = max(max_tilt_act, tilt_act)

            gim_deg = np.degrees(gim_cmd)
            th_kN = th_act / 1000.0  # actual actuator thrust
            Knorm = 0.0  # no gain schedule for PD outer loop

            # q_err sign (vs q_ref)
            q_err = quat_error(q_curr, q_ref_now)
            dq0_sign = "+" if q_err[0] >= 0 else "-"

            # Saturation
            gmax_deg = vehicle.gimbal_max_deg
            sat = "Y" if (abs(gim_deg[0]) >= gmax_deg - 0.5 or abs(gim_deg[1]) >= gmax_deg - 0.5) else "N"

            log_t.append(t)
            log_perr.append(r_err)
            log_verr.append(v_err)
            log_tilt_ref.append(tilt_ref)
            log_tilt_cmd.append(tilt_cmd)
            log_tilt_act.append(tilt_act)
            log_gimbal.append(gim_deg.copy())
            log_thrust.append(th_kN)
            log_Knorm.append(Knorm)
            log_dq0_sign.append(dq0_sign)
            log_sat.append(sat)

            t_log += 1.0

        final_pos = x[IDX_POS].copy()
        final_vel = x[IDX_VEL].copy()

    # Final log
    rp = ref.interpolate(t)
    r_err = np.linalg.norm(x[IDX_POS] - rp.r_I)
    v_err = np.linalg.norm(x[IDX_VEL] - rp.v_I)
    q_curr = x[IDX_QUAT]
    q_ref_now = rp.q_IB
    C_ref = quat_to_dcm(q_ref_now)
    tilt_ref = np.degrees(np.arccos(np.clip(C_ref[:,0][0], -1, 1)))
    if ctrl.last_q_des is not None:
        C_cmd = quat_to_dcm(ctrl.last_q_des)
        tilt_cmd = np.degrees(np.arccos(np.clip(C_cmd[:,0][0], -1, 1)))
    else:
        tilt_cmd = tilt_ref
    C_act = quat_to_dcm(q_curr)
    tilt_act = np.degrees(np.arccos(np.clip(C_act[:,0][0], -1, 1)))
    max_tilt_act = max(max_tilt_act, tilt_act)
    gim_deg = np.degrees(gim_cmd)
    th_kN = th_act / 1000.0
    Knorm = 0.0
    q_err = quat_error(q_curr, q_ref_now)
    dq0_sign = "+" if q_err[0] >= 0 else "-"
    gmax_deg = vehicle.gimbal_max_deg
    sat = "Y" if (abs(gim_deg[0]) >= gmax_deg - 0.5 or abs(gim_deg[1]) >= gmax_deg - 0.5) else "N"
    log_t.append(t)
    log_perr.append(r_err)
    log_verr.append(v_err)
    log_tilt_ref.append(tilt_ref)
    log_tilt_cmd.append(tilt_cmd)
    log_tilt_act.append(tilt_act)
    log_gimbal.append(gim_deg.copy())
    log_thrust.append(th_kN)
    log_Knorm.append(Knorm)
    log_dq0_sign.append(dq0_sign)
    log_sat.append(sat)

    # Build table
    table = []
    for i in range(len(log_t)):
        g = log_gimbal[i]
        table.append({
            't': log_t[i],
            'pos_err': log_perr[i],
            'vel_err': log_verr[i],
            'tilt_ref': log_tilt_ref[i],
            'tilt_cmd': log_tilt_cmd[i],
            'tilt_act': log_tilt_act[i],
            'gimbal_x': g[0],
            'gimbal_y': g[1],
            'thrust': log_thrust[i],
            'Knorm': log_Knorm[i],
            'dq0_sign': log_dq0_sign[i],
            'sat': log_sat[i]
        })

    # Touchdown metrics
    speed = np.linalg.norm(final_vel)
    tilt_final = tilt_act
    horiz_err = np.sqrt(final_pos[1]**2 + final_pos[2]**2)
    v_vert = final_vel[0]  # UEN: x is up, so negative is down
    v_horiz = np.sqrt(final_vel[1]**2 + final_vel[2]**2)

    passed = speed < 2.0 and horiz_err < 5.0 and tilt_final < 5.0

    max_gimbal = max(np.max(np.abs(log_gimbal), axis=0)[:2]) if log_gimbal else 0.0

    truth_log_dict = None
    if truth_log and truth_log_t:
        t_arr = np.array(truth_log_t)
        # Assertion: log must start at first truth_log interval with uniform truth_log spacing
        expected_first_t = 1.0 / truth_log_hz
        assert np.isclose(t_arr[0], expected_first_t, atol=dt_p / 10), (
            f"Truth log first sample t={t_arr[0]:.6f}, expected {expected_first_t:.6f}"
        )
        # Assertion: uniform spacing = 1/truth_log_hz
        expected_dt = 1.0 / truth_log_hz
        dt_diff = np.diff(t_arr)
        assert np.allclose(dt_diff, expected_dt, atol=expected_dt / 100), (
            f"Truth log dt not uniform: min={dt_diff.min():.6f}, "
            f"max={dt_diff.max():.6f}, expected={expected_dt:.6f}"
        )

        truth_log_dict = {
            't': t_arr,
            'r_I': np.array(truth_log_r_I),
            'v_I': np.array(truth_log_v_I),
            'q': np.array(truth_log_q),
            'omega_B': np.array(truth_log_omega_B),
            'a_I': np.array(truth_log_a_I),
            'mass': np.array(truth_log_mass),
        }

    # Nav estimation log (when nav="mekf")
    nav_log_dict = None
    nav_pos_err = 0.0
    if nav == "mekf" and nav_log_t:
        r_true_arr = np.array(nav_log_r_true)
        r_est_arr = np.array(nav_log_r_est)
        # Position error at final time (touchdown)
        nav_pos_err = float(np.linalg.norm(r_true_arr[-1] - r_est_arr[-1]))
        nav_log_dict = {
            't': np.array(nav_log_t),
            'r_true': r_true_arr,
            'v_true': np.array(nav_log_v_true),
            'q_true': np.array(nav_log_q_true),
            'r_est': r_est_arr,
            'v_est': np.array(nav_log_v_est),
            'q_est': np.array(nav_log_q_est),
            'b_a_est': np.array(nav_log_b_a_est),
            'b_g_est': np.array(nav_log_b_g_est),
            'P_diag': np.array(nav_log_P_diag),
        }

    # Reference trajectory log at 10 Hz
    ref_log_dict = None
    if ref_log_t:
        ref_log_dict = {
            't': np.array(ref_log_t),
            'r_I': np.array(ref_log_r),
            'v_I': np.array(ref_log_v),
            'q': np.array(ref_log_q),
            'thrust': np.array(ref_log_thrust),
            'gimbal': np.array(ref_log_gimbal),
            'mass': np.array(ref_log_mass),
        }

    # Control log at 10 Hz
    control_log_dict = None
    if ctrl_log_t:
        control_log_dict = {
            't': np.array(ctrl_log_t),
            'throttle_cmd': np.array(ctrl_log_throttle),
            'thrust_kN': np.array(ctrl_log_thrust_kN),
            'gimbal_deg': np.array(ctrl_log_gimbal_deg),
            'gimbal_act_deg': np.array(ctrl_log_gimbal_act_deg),
            'gimbal_rate_deg_s': np.array(ctrl_log_gimbal_rate_deg_s),
            'tilt_ref': np.array(ctrl_log_tilt_ref),
            'tilt_cmd': np.array(ctrl_log_tilt_cmd),
            'tilt_act': np.array(ctrl_log_tilt_act),
            'mode': np.array(ctrl_log_mode),
        }

    # Touchdown verdict with failed criteria
    failed_criteria = []
    if speed >= 2.0:
        failed_criteria.append(f"speed {speed:.1f} m/s > 2")
    if horiz_err >= 5.0:
        failed_criteria.append(f"horiz {horiz_err:.1f} m > 5")
    if tilt_final >= 5.0:
        failed_criteria.append(f"tilt {tilt_final:.1f} deg > 5")

    verdict_dict = {
        'passed': passed,
        'seed': seed if seed is not None else -1,
        'nav': nav,
        'speed': float(speed),
        'horiz_err': float(horiz_err),
        'tilt': float(tilt_final),
        'failed_criteria': failed_criteria,
        'contact_time': float(t),
    }

    return SimulationResult(
        contact_time=t,
        v_vert=v_vert,
        v_horiz=v_horiz,
        horiz_err=horiz_err,
        tilt=tilt_final,
        max_gimbal=max_gimbal,
        passed=passed,
        table=table,
        lcvx_status=lcvx_res.get("status", "unknown"),
        lcvx_tf=tn[-1],
        lcvx_fuel=lcvx_res.get("fuel_used", 0.0),
        detailed_log=detailed_log if log_detail else None,
        truth_log=truth_log_dict,
        nav_log=nav_log_dict,
        nav_pos_err=nav_pos_err,
        ref_log=ref_log_dict,
        control_log=control_log_dict,
        verdict=verdict_dict,
        replan_count=replan_count,
        replan_failures=replan_failures,
        replan_max_solve_time=replan_max_solve_time,
    )


def print_1hz_table(table: list[dict[str, Any]]) -> None:
    """Print the 1 Hz log table."""
    print("\n" + "=" * 130)
    header1 = (
        f"{'t':>5}  {'|pos err|':>8}  {'|vel err|':>8}  {'tilt_ref':>8}  "
        f"{'tilt_cmd':>8}  {'tilt_act':>8}  {'gimbal_x':>8}  {'gimbal_y':>8}  "
        f"{'thrust':>7}  {'||K||':>7}  {'dq0':>3}  {'sat':>3}"
    )
    header2 = (
        f"{'[s]':>5}  {'[m]':>8}  {'[m/s]':>8}  {'[deg]':>8}  {'[deg]':>8}  "
        f"{'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  {'[kN]':>7}  {'':>7}  "
        f"{'':>3}  {'':>3}"
    )
    print(header1)
    print(header2)
    print("-" * 130)
    for entry in table:
        row = (
            f"{entry['t']:5.1f}  {entry['pos_err']:8.2f}  {entry['vel_err']:8.2f}  "
            f"{entry['tilt_ref']:8.2f}  {entry['tilt_cmd']:8.2f}  "
            f"{entry['tilt_act']:8.2f}  {entry['gimbal_x']:8.2f}  "
            f"{entry['gimbal_y']:8.2f}  {entry['thrust']:7.1f}  "
            f"{entry['Knorm']:7.3f}  {entry['dq0_sign']:>3}  {entry['sat']:>3}"
        )
        print(row)


def print_detailed_log(detailed_log: list[dict[str, Any]]) -> None:
    """Print detailed control-step log for diagnostic window."""
    if not detailed_log:
        return
    print("\n" + "=" * 200)
    print("DETAILED CONTROL-STEP LOG (t=8.5 to 10.5 s, every 0.02 s):")
    header1 = (
        f"{'t':>5}  {'tilt_ref':>8}  {'tilt_cmd':>8}  {'tilt_act':>8}  "
        f"{'omega_des':>9}  {'omega_curr':>10}  {'pitch_err':>9}  "
        f"{'Kp*err':>8}  {'Kd*omega':>9}  {'gimbal_y':>8}  {'gim_act_y':>9}  "
        f"{'th_act':>7}  {'omega_d_meas':>11}  {'omega_d_pred':>11}"
    )
    header2 = (
        f"{'[s]':>5}  {'[deg]':>8}  {'[deg]':>8}  {'[deg]':>8}  "
        f"{'[deg/s]':>9}  {'[deg/s]':>10}  {'[deg]':>9}  {'[deg]':>8}  "
        f"{'[deg]':>9}  {'[deg]':>8}  {'[deg]':>9}  {'[kN]':>7}  "
        f"{'[deg/s^2]':>11}  {'[deg/s^2]':>11}"
    )
    print(header1)
    print(header2)
    print("-" * 200)
    for d in detailed_log:
        row = (
            f"{d['t']:5.2f}  {d['tilt_ref']:8.2f}  {d['tilt_cmd']:8.2f}  "
            f"{d['tilt_act']:8.2f}  {d['omega_des_y']:9.2f}  "
            f"{d['omega_curr_y']:10.2f}  {d['pitch_err_deg']:9.2f}  "
            f"{d['Kp_term']:8.2f}  {d['Kd_term']:9.2f}  {d['gimbal_y_deg']:8.2f}  "
            f"{d['gim_act_y_deg']:9.2f}  {d['th_act_kN']:7.2f}  "
            f"{d['omega_dot_meas']:11.2f}  {d['omega_dot_pred']:11.2f}"
        )
        print(row)