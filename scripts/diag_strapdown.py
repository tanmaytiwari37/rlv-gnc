#!/usr/bin/env python
"""
Diagnostic script for strapdown integration test - checks D, E, F, G.

D. Initial state: print truth q0, v0, r0 and strapdown q0, v0, r0. Must be identical.
E. Error at start: print pos/vel/att error at t = 0.01, 0.1, 1.0, 5.0, 20 s.
F. Oracle IMU: at each plant substep, call rigid_body_ode on TRUE state and form
   f_B = C^T (v_dot - g_I) and w_B = state[10:13]. Feed THESE into strapdown.
   If error becomes tiny, sensors.py computes f_B or w_B wrongly.
G. Compare sensors.py f_B to oracle f_B at t = 0, 5, 10, 20 s (print both vectors).
"""

import numpy as np
import yaml
import tempfile

from rlv_gnc.core.config import load_config, SensorConfig
from rlv_gnc.simulation import simulate_landing
from rlv_gnc.navigation.sensors import SensorSuite, IMUMeasurement
from rlv_gnc.core.quaternion import quat_mul, quat_to_dcm, quat_normalize, quat_exp
from rlv_gnc.dynamics.rigid_body_6dof import rigid_body_ode, IDX_POS, IDX_VEL, IDX_QUAT, IDX_OMEGA, IDX_MASS, make_initial_state


def strapdown_ode(state, f_B, omega_B, g_I):
    """Strapdown ODE: dr/dt=v, dv/dt=C*f_B+g, dq/dt=0.5*q⊗[0,omega]"""
    r = state[0:3]
    v = state[3:6]
    q = state[6:10]

    C_IB = quat_to_dcm(q)
    a_I = C_IB @ f_B + g_I

    wx, wy, wz = omega_B[0], omega_B[1], omega_B[2]
    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]
    qdot = np.array([
        0.5 * (-wx*q1 - wy*q2 - wz*q3),
        0.5 * (wx*q0 + wz*q2 - wy*q3),
        0.5 * (wy*q0 - wz*q1 + wx*q3),
        0.5 * (wz*q0 + wy*q1 - wx*q2),
    ])

    return np.concatenate([v, a_I, qdot])


def rk4_step(state, f_B, omega_B, g_I, dt):
    """RK4 step for strapdown equations"""
    k1 = strapdown_ode(state, f_B, omega_B, g_I)
    k2 = strapdown_ode(state + 0.5*dt*k1, f_B, omega_B, g_I)
    k3 = strapdown_ode(state + 0.5*dt*k2, f_B, omega_B, g_I)
    k4 = strapdown_ode(state + dt*k3, f_B, omega_B, g_I)
    new_state = state + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
    new_state[6:10] = quat_normalize(new_state[6:10])
    return new_state


def main():
    # Load config and create a version with 500 Hz truth log (dt_nav = 0.002)
    with open("configs/vehicle.yaml", "r") as f:
        config_dict = yaml.safe_load(f)
    config_dict["sim"]["dt_nav"] = 0.002  # 500 Hz truth log

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config_dict, f)
        temp_config = f.name

    cfg = load_config(temp_config)

    # Create sensor config with zero noise and zero bias
    zero_sensor_config = SensorConfig(
        imu_rate=500.0,
        accel_noise=0.0,
        gyro_noise=0.0,
        accel_bias_rw=0.0,
        gyro_bias_rw=0.0,
        gnss_rate=5.0,
        gnss_pos_noise=0.0,
        gnss_vel_noise=0.0,
        radar_rate=20.0,
        radar_noise=0.0,
    )

    # Run simulation with truth logging at 500 Hz
    print("Running simulation with truth logging (500 Hz)...")
    result = simulate_landing(cfg, seed=42, truth_log=True)

    if result.truth_log is None:
        raise RuntimeError("Truth log not generated")

    truth = result.truth_log
    t_truth = truth["t"]
    r_I_truth = truth["r_I"]
    v_I_truth = truth["v_I"]
    q_truth = truth["q"]
    omega_B_truth = truth["omega_B"]
    a_I_truth = truth["a_I"]
    mass_truth = truth["mass"]

    print(f"Truth log: {len(t_truth)} samples from {t_truth[0]:.3f} to {t_truth[-1]:.3f} s")

    # Gravity in inertial frame (UEN: x=up)
    gravity_I = np.array([-9.80665, 0.0, 0.0])

    # Use truth log samples directly up to 20s
    mask = t_truth <= 20.0
    t_imu = t_truth[mask]
    r_I_imu = r_I_truth[mask]
    v_I_imu = v_I_truth[mask]
    q_imu = q_truth[mask]
    omega_B_imu = omega_B_truth[mask]
    a_I_imu = a_I_truth[mask]
    mass_imu = mass_truth[mask]

    print(f"\nUsing truth log samples (t <= 20s): {len(t_imu)} samples")
    print(f"Time range: {t_imu[0]:.3f} to {t_imu[-1]:.3f} s")
    print(f"dt samples: {np.diff(t_imu[:6])}")

    # ========================================================================
    # CHECK D: Initial state comparison
    # ========================================================================
    print("\n" + "="*70)
    print("CHECK D: INITIAL STATE COMPARISON")
    print("="*70)
    print("Truth initial state:")
    print(f"  r0 (UEN):        {r_I_imu[0]}")
    print(f"  v0 (UEN):        {v_I_imu[0]}")
    print(f"  q0 (Hamilton):   {q_imu[0]}")
    print(f"  omega0 (body):   {omega_B_imu[0]}")
    print(f"  mass0:           {mass_imu[0]:.3f} kg")

    # Strapdown initial state (same as truth in test)
    strap_r0 = r_I_imu[0].copy()
    strap_v0 = v_I_imu[0].copy()
    strap_q0 = q_imu[0].copy()
    print("\nStrapdown initial state:")
    print(f"  r0 (UEN):        {strap_r0}")
    print(f"  v0 (UEN):        {strap_v0}")
    print(f"  q0 (Hamilton):   {strap_q0}")

    # Differences
    print("\nDifferences (truth - strapdown):")
    print(f"  dr: {np.linalg.norm(r_I_imu[0] - strap_r0):.10e} m")
    print(f"  dv: {np.linalg.norm(v_I_imu[0] - strap_v0):.10e} m/s")
    print(f"  dq: {np.linalg.norm(q_imu[0] - strap_q0):.10e}")

    # ========================================================================
    # CHECK E: Error at specific time points
    # ========================================================================
    print("\n" + "="*70)
    print("CHECK E: ERROR AT SPECIFIC TIMES (zero-noise/bias strapdown)")
    print("="*70)

    # Run strapdown with zero-noise IMU from truth log
    strap_state = np.concatenate([r_I_imu[0], v_I_imu[0], q_imu[0]])
    r_I_strap = [strap_state[0:3].copy()]
    v_I_strap = [strap_state[3:6].copy()]
    q_strap = [strap_state[6:10].copy()]

    for i in range(len(t_imu) - 1):
        dt = t_imu[i+1] - t_imu[i]
        C_IB_i = quat_to_dcm(q_imu[i])
        C_BI_i = C_IB_i.T
        a_I_i = a_I_imu[i]
        specific_force_B = C_BI_i @ (a_I_i - gravity_I)
        omega_B_meas = omega_B_imu[i]
        strap_state = rk4_step(strap_state, specific_force_B, omega_B_meas, gravity_I, dt)
        r_I_strap.append(strap_state[0:3].copy())
        v_I_strap.append(strap_state[3:6].copy())
        q_strap.append(strap_state[6:10].copy())

    r_I_strap = np.array(r_I_strap)
    v_I_strap = np.array(v_I_strap)
    q_strap = np.array(q_strap)

    # Check errors at specific times
    check_times = [0.01, 0.1, 1.0, 5.0, 20.0]
    print(f"{'Time (s)':>8}  {'Pos err (m)':>14}  {'Vel err (m/s)':>14}  {'Att err (deg)':>14}")
    print("-"*60)
    for ct in check_times:
        idx = np.argmin(np.abs(t_imu - ct))
        pos_err = np.linalg.norm(r_I_strap[idx] - r_I_imu[idx])
        vel_err = np.linalg.norm(v_I_strap[idx] - v_I_imu[idx])
        q_err = quat_mul(q_strap[idx], np.array([q_imu[idx,0], -q_imu[idx,1], -q_imu[idx,2], -q_imu[idx,3]]))
        if q_err[0] < 0:
            q_err = -q_err
        angle = 2.0 * np.arccos(np.clip(q_err[0], -1.0, 1.0))
        att_err_deg = np.degrees(angle)
        print(f"{ct:8.2f}  {pos_err:14.6e}  {vel_err:14.6e}  {att_err_deg:14.6e}")

    # ========================================================================
    # CHECK F: Oracle IMU test
    # ========================================================================
    print("\n" + "="*70)
    print("CHECK F: ORACLE IMU TEST (using plant ODE on true state)")
    print("="*70)

    # Build vehicle and env config for rigid_body_ode
    vehicle = cfg.vehicle
    env = cfg.environment

    # We need to call rigid_body_ode at each plant substep
    # The truth log is at 500 Hz (dt_nav = 0.002), but the plant runs at dt_plant
    # Let's reconstruct the plant steps from the simulation

    # Re-run simulation to get the plant-level states
    # Actually, we can call rigid_body_ode at each truth log point using the
    # actual thrust and gimbal from the simulation
    # But we don't have those in the truth log directly.
    # Let's instead simulate again with detailed logging to get thrust/gimbal at each plant step.

    # Alternative: run a shorter simulation with logging to get the oracle
    from rlv_gnc.dynamics.atmosphere import create_atmosphere
    from rlv_gnc.dynamics.actuators import create_actuators
    from rlv_gnc.core.integrator import rk4_step_6dof
    from rlv_gnc.guidance.lcvx_3dof import LCvX3DOF, LCvX3DOFConfig, solve_lcvx_3dof
    from rlv_gnc.control.cascade import CascadeController, CascadeConfig
    from rlv_gnc.guidance.trajectory import Trajectory

    # Build LCvX trajectory
    lcvx_cfg = LCvX3DOFConfig(
        N_nodes=100, max_iters=cfg.guidance.max_iters_cold,
        trust_region_initial=cfg.guidance.trust_region_initial,
        trust_region_min=cfg.guidance.trust_region_min,
        virtual_control_weight=cfg.guidance.virtual_control_weight,
        glide_slope_angle_deg=cfg.guidance.glide_slope_angle_deg,
        max_tilt_deg=cfg.guidance.max_tilt_deg,
        max_omega_deg_s=cfg.guidance.max_omega_deg_s,
        solver="CLARABEL", verbose=False
    )
    r0 = np.array([cfg.sim.init_altitude, 0.0, cfg.sim.init_downrange])
    v0 = np.array(cfg.sim.init_velocity)
    m0 = vehicle.mass_wet
    r_tgt = np.array([10.0, 0.0, 0.0])
    v_tgt = np.array([-0.75, 0.0, 0.0])
    t_go = 42.0

    lcvx = LCvX3DOF(lcvx_cfg, vehicle, env, cfg.guidance)
    lcvx_res = lcvx.solve(r0, v0, m0, r_tgt, v_tgt, t_go)
    ref = Trajectory.from_lcvx_solution(lcvx_res)

    # Build controller
    cascade_cfg = CascadeConfig(
        omega_outer=0.1,
        omega_inner=0.7, zeta_inner=0.8,
        control_rate=cfg.control.control_rate,
        gimbal_rate_max_deg_s=vehicle.gimbal_rate_max_deg_s,
        max_tilt_deg=30.0,
        terminal_altitude=10.0,
        v_td=-0.75,
        k_v=1.0,
        k_iv=0.25
    )
    ctrl = CascadeController(cascade_cfg, vehicle, cfg.control, cfg.sim)
    ctrl.set_reference_trajectory(ref)

    from rlv_gnc.dynamics.rigid_body_6dof import make_initial_state

    # Initial state
    rp0 = ref.interpolate(0.0)
    init_q = rp0.q_IB
    init_pitch = np.degrees(2.0 * init_q[2])
    init_yaw = np.degrees(2.0 * init_q[1])
    x = make_initial_state(cfg.sim.init_altitude, cfg.sim.init_downrange,
        np.array(cfg.sim.init_velocity), (0., init_pitch, init_yaw), (0.,0.,0.), vehicle.mass_wet)

    dt_p = cfg.sim.dt_plant
    dt_c = cfg.sim.dt_control
    atm = create_atmosphere(env)
    act = create_actuators(vehicle)

    # Initial thrust from reference trajectory at t=0
    th_mag_0 = ref.thrust[0]
    act.reset(thrust_init=th_mag_0, gimbal_init=np.zeros(3))

    # Proper normalized thrust command
    th_cmd = (th_mag_0 - vehicle.thrust_min) / (vehicle.thrust_max - vehicle.thrust_min)
    gim_cmd = np.zeros(3)

    t = 0.0
    t_cmd = dt_c

    # Store plant step data
    plant_t = []
    plant_r = []
    plant_v = []
    plant_q = []
    plant_omega = []
    plant_a_I = []
    plant_thrust = []
    plant_gimbal = []
    plant_mass = []

    max_time = 20.0
    while t < max_time and x[IDX_POS][0] > 0.0:
        # Plant step
        th_act, gim_act = act.step(th_cmd, gim_cmd, dt_p)
        alt = max(x[IDX_POS][0], 0.0)
        rho = atm.get_density(alt)
        wind = atm.get_wind(alt)
        u = np.array([th_cmd, gim_cmd[0], gim_cmd[1], gim_cmd[2]])

        # Compute acceleration using rigid_body_ode
        xdot = rigid_body_ode(x, u, t, vehicle, env, rho, wind, th_act, gim_act)
        a_I = xdot[IDX_VEL].copy()

        # Store plant state
        plant_t.append(t)
        plant_r.append(x[IDX_POS].copy())
        plant_v.append(x[IDX_VEL].copy())
        plant_q.append(x[IDX_QUAT].copy())
        plant_omega.append(x[IDX_OMEGA].copy())
        plant_a_I.append(a_I)
        plant_thrust.append(th_act)
        plant_gimbal.append(gim_act.copy())
        plant_mass.append(x[IDX_MASS])

        # Step plant
        x = rk4_step_6dof(rigid_body_ode, x, u, dt_p, t=t,
                          vehicle=vehicle, env=env, atmosphere_rho=rho,
                          wind_vel=wind, thrust_actual=th_act, gimbal_actual=gim_act)
        t += dt_p

        # Control
        if t >= t_cmd - dt_p/2:
            rp = ref.interpolate(t)
            th_cmd, gim_cmd = ctrl.compute_control(x, t, x)
            th_cmd = np.clip(th_cmd, 0.0, 1.0)
            t_cmd += dt_c

    plant_t = np.array(plant_t)
    plant_r = np.array(plant_r)
    plant_v = np.array(plant_v)
    plant_q = np.array(plant_q)
    plant_omega = np.array(plant_omega)
    plant_a_I = np.array(plant_a_I)
    plant_thrust = np.array(plant_thrust)
    plant_gimbal = np.array(plant_gimbal)
    plant_mass = np.array(plant_mass)

    print(f"Plant steps: {len(plant_t)} from {plant_t[0]:.3f} to {plant_t[-1]:.3f} s")

    # Now run strapdown using oracle IMU (from plant ODE on true state)
    # Oracle: f_B = C^T (v_dot - g_I), w_B = state[10:13] (omega_B)
    strap_state_oracle = np.concatenate([plant_r[0], plant_v[0], plant_q[0]])
    r_I_oracle = [strap_state_oracle[0:3].copy()]
    v_I_oracle = [strap_state_oracle[3:6].copy()]
    q_oracle = [strap_state_oracle[6:10].copy()]

    # Oracle f_B and omega_B at each plant step
    oracle_f_B = []
    oracle_omega_B = []

    for i in range(len(plant_t) - 1):
        dt = plant_t[i+1] - plant_t[i]

        # Oracle IMU: compute from true state derivative
        # f_B = C_BI * (a_I - g_I)
        C_IB_i = quat_to_dcm(plant_q[i])
        C_BI_i = C_IB_i.T
        f_B_oracle = C_BI_i @ (plant_a_I[i] - gravity_I)
        omega_B_oracle = plant_omega[i].copy()

        oracle_f_B.append(f_B_oracle)
        oracle_omega_B.append(omega_B_oracle)

        # RK4 step with oracle IMU
        strap_state_oracle = rk4_step(strap_state_oracle, f_B_oracle, omega_B_oracle, gravity_I, dt)
        r_I_oracle.append(strap_state_oracle[0:3].copy())
        v_I_oracle.append(strap_state_oracle[3:6].copy())
        q_oracle.append(strap_state_oracle[6:10].copy())

    oracle_f_B = np.array(oracle_f_B)
    oracle_omega_B = np.array(oracle_omega_B)
    r_I_oracle = np.array(r_I_oracle)
    v_I_oracle = np.array(v_I_oracle)
    q_oracle = np.array(q_oracle)

    # Interpolate oracle strapdown to truth log times for comparison
    from scipy.interpolate import interp1d

    # We need to compare at the truth log times
    # For position/velocity, use linear interpolation
    # For quaternion, use slerp (approximate with linear for small errors)

    # Let's just evaluate at the plant step times vs truth at same times
    # Find truth indices closest to plant times
    print("\nOracle strapdown errors at plant step times:")
    print(f"{'Time (s)':>8}  {'Pos err (m)':>14}  {'Vel err (m/s)':>14}  {'Att err (deg)':>14}")
    print("-"*60)

    for ct in check_times:
        if ct > plant_t[-1]:
            continue
        idx = np.argmin(np.abs(plant_t - ct))
        pos_err = np.linalg.norm(r_I_oracle[idx] - plant_r[idx])
        vel_err = np.linalg.norm(v_I_oracle[idx] - plant_v[idx])
        q_err = quat_mul(q_oracle[idx], np.array([plant_q[idx,0], -plant_q[idx,1], -plant_q[idx,2], -plant_q[idx,3]]))
        if q_err[0] < 0:
            q_err = -q_err
        angle = 2.0 * np.arccos(np.clip(q_err[0], -1.0, 1.0))
        att_err_deg = np.degrees(angle)
        print(f"{plant_t[idx]:8.3f}  {pos_err:14.6e}  {vel_err:14.6e}  {att_err_deg:14.6e}")

    # Max errors over full trajectory
    pos_errors = np.linalg.norm(r_I_oracle - plant_r[:len(r_I_oracle)], axis=1)
    vel_errors = np.linalg.norm(v_I_oracle - plant_v[:len(v_I_oracle)], axis=1)
    att_errors = []
    for i in range(len(q_oracle)):
        q_err = quat_mul(q_oracle[i], np.array([plant_q[i,0], -plant_q[i,1], -plant_q[i,2], -plant_q[i,3]]))
        if q_err[0] < 0:
            q_err = -q_err
        angle = 2.0 * np.arccos(np.clip(q_err[0], -1.0, 1.0))
        att_errors.append(np.degrees(angle))
    att_errors = np.array(att_errors)

    print(f"\nMax oracle position error:  {np.max(pos_errors):.6e} m")
    print(f"Max oracle velocity error:  {np.max(vel_errors):.6e} m/s")
    print(f"Max oracle attitude error:  {np.max(att_errors):.6e} deg")

    # ========================================================================
    # CHECK G: Compare sensors.py f_B to oracle f_B
    # ========================================================================
    print("\n" + "="*70)
    print("CHECK G: COMPARE sensors.py f_B vs ORACLE f_B")
    print("="*70)

    # Create sensor suite with zero noise/bias
    sensor_suite = SensorSuite(zero_sensor_config, seed=42)

    # We need to call step_imu at each plant step time
    # But sensors.py has its own timing (imu_rate = 500 Hz)
    # Let's manually call step_imu at the truth log times (500 Hz) and compare

    # First, let's also get the oracle f_B at truth log times by interpolation
    f_B_oracle_interp = []
    omega_B_oracle_interp = []

    for i in range(len(t_imu)):
        # Find nearest plant step
        idx = np.argmin(np.abs(plant_t - t_imu[i]))
        C_IB_i = quat_to_dcm(plant_q[idx])
        C_BI_i = C_IB_i.T
        f_B = C_BI_i @ (plant_a_I[idx] - gravity_I)
        omega_B = plant_omega[idx]
        f_B_oracle_interp.append(f_B)
        omega_B_oracle_interp.append(omega_B)

    f_B_oracle_interp = np.array(f_B_oracle_interp)
    omega_B_oracle_interp = np.array(omega_B_oracle_interp)

    # Now get sensors.py IMU measurements at truth log times
    # We need to call step_imu with the correct inputs
    # step_imu expects: true_accel_B, true_omega_B, gravity_I, C_IB
    # But note: sensors.py uses true_accel_B (acceleration in body frame), not a_I!
    # Let's compute true_accel_B = C_BI * a_I

    sensor_suite.reset(seed=42)
    sensor_f_B = []
    sensor_omega_B = []

    for i in range(len(t_imu)):
        # We need to provide the true state at this time
        # true_accel_B = C_BI * a_I (body frame acceleration)
        C_IB_i = quat_to_dcm(q_imu[i])
        C_BI_i = C_IB_i.T
        true_accel_B = C_BI_i @ a_I_imu[i]
        true_omega_B = omega_B_imu[i]

        meas = sensor_suite.step_imu(t_imu[i], true_accel_B, true_omega_B, gravity_I, C_IB_i)
        if meas is not None:
            sensor_f_B.append(meas.accel)
            sensor_omega_B.append(meas.gyro)
        else:
            sensor_f_B.append(None)
            sensor_omega_B.append(None)

    sensor_f_B = np.array([x for x in sensor_f_B if x is not None])
    sensor_omega_B = np.array([x for x in sensor_omega_B if x is not None])

    print(f"Sensor suite produced {len(sensor_f_B)} IMU measurements")
    print(f"Oracle has {len(f_B_oracle_interp)} samples at truth log times")

    # Compare at specific times
    print(f"\n{'Time (s)':>8}  {'|f_B sensor - oracle|':>25}  {'|omega sensor - oracle|':>25}")
    print("-"*70)
    for ct in check_times:
        idx = np.argmin(np.abs(t_imu - ct))
        if idx < len(sensor_f_B):
            f_diff = np.linalg.norm(sensor_f_B[idx] - f_B_oracle_interp[idx])
            w_diff = np.linalg.norm(sensor_omega_B[idx] - omega_B_oracle_interp[idx])
            print(f"{ct:8.2f}  {f_diff:25.6e}  {w_diff:25.6e}")

    # Print vectors at t=0, 5, 10, 20
    print("\nVector comparison at specific times:")
    for ct in [0.0, 5.0, 10.0, 20.0]:
        idx = np.argmin(np.abs(t_imu - ct))
        if idx < len(sensor_f_B):
            print(f"\n  t = {ct:.1f} s:")
            print(f"    sensors.py f_B:    {sensor_f_B[idx]}")
            print(f"    oracle f_B:        {f_B_oracle_interp[idx]}")
            print(f"    diff:              {sensor_f_B[idx] - f_B_oracle_interp[idx]}")
            print(f"    sensors.py omega:  {sensor_omega_B[idx]}")
            print(f"    oracle omega:      {omega_B_oracle_interp[idx]}")
            print(f"    diff:              {sensor_omega_B[idx] - omega_B_oracle_interp[idx]}")

    # Final summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Oracle strapdown max pos error:   {np.max(pos_errors):.6e} m")
    print(f"Oracle strapdown max vel error:   {np.max(vel_errors):.6e} m/s")
    print(f"Oracle strapdown max att error:   {np.max(att_errors):.6e} deg")
    print(f"\nIf oracle errors are tiny but original strapdown has errors,")
    print(f"the bug is in sensors.py IMU computation.")
    print(f"\nIf oracle errors are also large, the bug is in the ODE/integration.")


if __name__ == "__main__":
    main()