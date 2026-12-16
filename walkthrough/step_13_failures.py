"""
Step 13: Failure Case Analysis

Tests two failure cases with seed 0, nav="mekf":
(a) gnss_outage=(20.0, 35.0): no GNSS updates in that window (IMU + radar only)
(b) thrust_drop=(15.0, 0.90): plant thrust x0.90 from t=15 s, NOT known to controller or filter

Prints for each case and the nominal: touchdown metrics, pass/fail, max nav position/velocity error and its 3-sigma during the run.
"""

import numpy as np

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.landing_sim import simulate_landing


def compute_nav_errors(nav_log):
    """Compute max nav position/velocity errors and 3-sigma bounds from nav_log."""
    if nav_log is None:
        return None, None, None, None, None, None

    r_true = nav_log['r_true']
    v_true = nav_log['v_true']
    r_est = nav_log['r_est']
    v_est = nav_log['v_est']
    P_diag = nav_log['P_diag']

    # Position error
    pos_err = np.linalg.norm(r_true - r_est, axis=1)
    # Velocity error
    vel_err = np.linalg.norm(v_true - v_est, axis=1)

    # 3-sigma bounds from covariance diagonal
    # P_diag[0:3] = position variance, P_diag[3:6] = velocity variance
    pos_3sig = 3.0 * np.sqrt(np.sum(P_diag[:, 0:3], axis=1))
    vel_3sig = 3.0 * np.sqrt(np.sum(P_diag[:, 3:6], axis=1))

    max_pos_err = np.max(pos_err)
    max_vel_err = np.max(vel_err)
    max_pos_3sig = np.max(pos_3sig)
    max_vel_3sig = np.max(vel_3sig)

    return max_pos_err, max_pos_3sig, max_vel_err, max_vel_3sig, pos_err, vel_err


def run_case(name, cfg, **kwargs):
    """Run a simulation case and return results."""
    print(f"\n{'='*80}")
    print(f"CASE: {name}")
    print(f"{'='*80}")

    result = simulate_landing(cfg, seed=0, nav="mekf", truth_log=True, **kwargs)

    # Touchdown metrics
    speed = np.sqrt(result.v_vert**2 + result.v_horiz**2)
    passed = result.passed

    print(f"\n--- TOUCHDOWN METRICS ---")
    print(f"Contact time:     {result.contact_time:.3f} s")
    print(f"Vertical speed:   {result.v_vert:.3f} m/s")
    print(f"Horizontal speed: {result.v_horiz:.3f} m/s")
    print(f"Total speed:      {speed:.3f} m/s")
    print(f"Horizontal error: {result.horiz_err:.3f} m")
    print(f"Tilt:             {result.tilt:.3f} deg")
    print(f"Max gimbal:       {result.max_gimbal:.3f} deg")
    print(f"Passed:           {passed}")

    # Nav estimation errors
    if result.nav_log is not None:
        max_pos_err, max_pos_3sig, max_vel_err, max_vel_3sig, _, _ = compute_nav_errors(result.nav_log)
        print(f"\n--- MAX NAV ERRORS (during run) ---")
        print(f"Max position error: {max_pos_err:.3f} m (3-sigma bound: {max_pos_3sig:.3f} m)")
        print(f"Max velocity error: {max_vel_err:.3f} m/s (3-sigma bound: {max_vel_3sig:.3f} m/s)")

    return result, speed, passed, max_pos_err if result.nav_log else None, max_pos_3sig if result.nav_log else None, max_vel_err if result.nav_log else None, max_vel_3sig if result.nav_log else None


def main():
    cfg = load_config("configs/vehicle.yaml")

    print("="*80)
    print("STEP 13: FAILURE CASE ANALYSIS")
    print("="*80)
    print("\nRunning with seed=0, nav=mekf")

    # Case 1: Nominal
    nominal_result, nominal_speed, nominal_passed, nominal_max_pos_err, nominal_max_pos_3sig, nominal_max_vel_err, nominal_max_vel_3sig = run_case(
        "NOMINAL", cfg
    )

    # Case 2: GNSS outage (20.0, 35.0)
    gnss_result, gnss_speed, gnss_passed, gnss_max_pos_err, gnss_max_pos_3sig, gnss_max_vel_err, gnss_max_vel_3sig = run_case(
        "GNSS OUTAGE (20.0-35.0s)", cfg, gnss_outage=(20.0, 35.0)
    )

    # Case 3: Thrust drop (15.0, 0.90)
    thrust_result, thrust_speed, thrust_passed, thrust_max_pos_err, thrust_max_pos_3sig, thrust_max_vel_err, thrust_max_vel_3sig = run_case(
        "THRUST DROP (15.0s, 0.90x)", cfg, thrust_drop=(15.0, 0.90)
    )

    # Summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    print(f"{'Case':<30} {'Speed':>8} {'HorizErr':>10} {'Tilt':>8} {'Pass':>6} {'MaxPosErr':>11} {'3sigPos':>10} {'MaxVelErr':>11} {'3sigVel':>10}")
    print(f"{'':<30} {'[m/s]':>8} {'[m]':>10} {'[deg]':>8} {'':>6} {'[m]':>11} {'[m]':>10} {'[m/s]':>11} {'[m/s]':>10}")
    print("-"*115)
    print(f"{'Nominal':<30} {nominal_speed:>8.3f} {nominal_result.horiz_err:>10.3f} {nominal_result.tilt:>8.3f} {str(nominal_passed):>6} {nominal_max_pos_err:>11.3f} {nominal_max_pos_3sig:>10.3f} {nominal_max_vel_err:>11.3f} {nominal_max_vel_3sig:>10.3f}")
    print(f"{'GNSS Outage (20-35s)':<30} {gnss_speed:>8.3f} {gnss_result.horiz_err:>10.3f} {gnss_result.tilt:>8.3f} {str(gnss_passed):>6} {gnss_max_pos_err:>11.3f} {gnss_max_pos_3sig:>10.3f} {gnss_max_vel_err:>11.3f} {gnss_max_vel_3sig:>10.3f}")
    print(f"{'Thrust Drop (15s, 0.90x)':<30} {thrust_speed:>8.3f} {thrust_result.horiz_err:>10.3f} {thrust_result.tilt:>8.3f} {str(thrust_passed):>6} {thrust_max_pos_err:>11.3f} {thrust_max_pos_3sig:>10.3f} {thrust_max_vel_err:>11.3f} {thrust_max_vel_3sig:>10.3f}")

    # Deltas vs nominal
    print("\n--- DELTAS vs NOMINAL ---")
    print(f"GNSS Outage:  dSpeed={gnss_speed - nominal_speed:+.3f}, dHorizErr={gnss_result.horiz_err - nominal_result.horiz_err:+.3f}, dTilt={gnss_result.tilt - nominal_result.tilt:+.3f}")
    print(f"Thrust Drop:  dSpeed={thrust_speed - nominal_speed:+.3f}, dHorizErr={thrust_result.horiz_err - nominal_result.horiz_err:+.3f}, dTilt={thrust_result.tilt - nominal_result.tilt:+.3f}")

    return {
        'nominal': (nominal_result, nominal_speed, nominal_passed, nominal_max_pos_err, nominal_max_pos_3sig, nominal_max_vel_err, nominal_max_vel_3sig),
        'gnss_outage': (gnss_result, gnss_speed, gnss_passed, gnss_max_pos_err, gnss_max_pos_3sig, gnss_max_vel_err, gnss_max_vel_3sig),
        'thrust_drop': (thrust_result, thrust_speed, thrust_passed, thrust_max_pos_err, thrust_max_pos_3sig, thrust_max_vel_err, thrust_max_vel_3sig),
    }


if __name__ == "__main__":
    main()
