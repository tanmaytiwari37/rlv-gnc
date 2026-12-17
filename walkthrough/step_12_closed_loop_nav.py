"""
Step 12: Closed-Loop Landing with MEKF Navigation

Compare nav="truth" vs nav="mekf" for seed 0 and run 30-case dispersion study.
"""

import numpy as np
from scipy.stats import chi2

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.landing_sim import simulate_landing


def run_comparison():
    """Run seed 0 comparison and 30-case dispersion study."""
    cfg = load_config()

    print("="*80)
    print("STEP 12: CLOSED-LOOP LANDING WITH MEKF NAVIGATION")
    print("="*80)

    # --- Seed 0 Comparison ---
    print("\n--- SEED 0 COMPARISON (nav=truth vs nav=mekf) ---")
    result_truth = simulate_landing(cfg, seed=0, nav="truth", truth_log=True)
    result_mekf = simulate_landing(cfg, seed=0, nav="mekf", truth_log=True)

    print(f"\n{'Metric':<20} {'nav=truth':>12} {'nav=mekf':>12} {'Delta':>12}")
    print("-"*60)

    metrics = [
        ("Contact time [s]", result_truth.contact_time, result_mekf.contact_time),
        ("v_vert [m/s]", result_truth.v_vert, result_mekf.v_vert),
        ("v_horiz [m/s]", result_truth.v_horiz, result_mekf.v_horiz),
        ("horiz_err [m]", result_truth.horiz_err, result_mekf.horiz_err),
        ("tilt [deg]", result_truth.tilt, result_mekf.tilt),
        ("max_gimbal [deg]", result_truth.max_gimbal, result_mekf.max_gimbal),
    ]

    for name, t_val, m_val in metrics:
        delta = m_val - t_val
        print(f"{name:<20} {t_val:>12.3f} {m_val:>12.3f} {delta:>+12.3f}")

    print(f"\n{'Passed':<20} {str(result_truth.passed):>12} {str(result_mekf.passed):>12}")

    # --- Nav estimation errors at touchdown (if nav_log available) ---
    if result_mekf.nav_log is not None:
        nav = result_mekf.nav_log
        # Last logged point (closest to touchdown)
        idx = -1
        r_true = nav['r_true'][idx]
        v_true = nav['v_true'][idx]
        q_true = nav['q_true'][idx]
        r_est = nav['r_est'][idx]
        v_est = nav['v_est'][idx]
        q_est = nav['q_est'][idx]

        from rlv_gnc.core.quaternion import quat_to_dcm, quat_mul

        pos_err = np.linalg.norm(r_true - r_est)
        vel_err = np.linalg.norm(v_true - v_est)

        C_true = quat_to_dcm(q_true)
        C_est = quat_to_dcm(q_est)
        x_true = C_true[:, 0]
        x_est = C_est[:, 0]
        cos_tilt = np.clip(np.dot(x_true, x_est), -1.0, 1.0)
        tilt_err = np.degrees(np.arccos(cos_tilt))

        print(f"\n--- NAV ESTIMATION ERRORS AT TOUCHDOWN (seed 0) ---")
        print(f"Position error:  {pos_err:.3f} m")
        print(f"Velocity error:  {vel_err:.3f} m/s")
        print(f"Attitude error:  {tilt_err:.3f} deg")

        # 1-sigma bounds from P_diag
        P_diag = nav['P_diag'][idx]
        pos_1sig = np.sqrt(np.sum(P_diag[0:3]))
        vel_1sig = np.sqrt(np.sum(P_diag[3:6]))
        att_1sig = np.degrees(np.sqrt(np.sum(P_diag[6:9])))
        print(f"\n1-sigma bounds at touchdown:")
        print(f"  Position: {pos_1sig:.3f} m")
        print(f"  Velocity: {vel_1sig:.3f} m/s")
        print(f"  Attitude: {att_1sig:.3f} deg")

    # --- 30-Case Dispersion Study (nav=mekf) ---
    print("\n" + "="*80)
    print("--- 30-CASE DISPERSION STUDY (nav=mekf) ---")
    print("="*80)

    np.random.seed(42)
    results = []

    for i in range(30):
        seed = i
        result = simulate_landing(cfg, seed=seed, nav="mekf")
        results.append(result)
        print(f"Seed {seed:2d}: pass={result.passed}, "
              f"v_vert={result.v_vert:.3f}, v_horiz={result.v_horiz:.3f}, "
              f"horiz_err={result.horiz_err:.3f}, tilt={result.tilt:.3f}, "
              f"max_gimbal={result.max_gimbal:.3f}")

    passed = [r for r in results if r.passed]
    print(f"\nPass rate: {len(passed)}/30 = {len(passed)/30*100:.1f}%")

    # Statistics
    v_vert_vals = [r.v_vert for r in results]
    v_horiz_vals = [r.v_horiz for r in results]
    horiz_err_vals = [r.horiz_err for r in results]
    tilt_vals = [r.tilt for r in results]
    max_gimbal_vals = [r.max_gimbal for r in results]

    print(f"\n--- STATISTICS (nav=mekf, 30 seeds) ---")
    print(f"{'Metric':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print("-"*60)
    print(f"{'v_vert [m/s]':<20} {np.mean(v_vert_vals):>10.3f} {np.std(v_vert_vals):>10.3f} {np.min(v_vert_vals):>10.3f} {np.max(v_vert_vals):>10.3f}")
    print(f"{'v_horiz [m/s]':<20} {np.mean(v_horiz_vals):>10.3f} {np.std(v_horiz_vals):>10.3f} {np.min(v_horiz_vals):>10.3f} {np.max(v_horiz_vals):>10.3f}")
    print(f"{'horiz_err [m]':<20} {np.mean(horiz_err_vals):>10.3f} {np.std(horiz_err_vals):>10.3f} {np.min(horiz_err_vals):>10.3f} {np.max(horiz_err_vals):>10.3f}")
    print(f"{'tilt [deg]':<20} {np.mean(tilt_vals):>10.3f} {np.std(tilt_vals):>10.3f} {np.min(tilt_vals):>10.3f} {np.max(tilt_vals):>10.3f}")
    print(f"{'max_gimbal [deg]':<20} {np.mean(max_gimbal_vals):>10.3f} {np.std(max_gimbal_vals):>10.3f} {np.min(max_gimbal_vals):>10.3f} {np.max(max_gimbal_vals):>10.3f}")

    # --- 30-Case Dispersion Study (nav=truth) for comparison ---
    print("\n" + "="*80)
    print("--- 30-CASE DISPERSION STUDY (nav=truth, for comparison) ---")
    print("="*80)

    np.random.seed(42)
    results_truth = []

    for i in range(30):
        seed = i
        result = simulate_landing(cfg, seed=seed, nav="truth")
        results_truth.append(result)

    passed_truth = [r for r in results_truth if r.passed]
    print(f"Pass rate: {len(passed_truth)}/30 = {len(passed_truth)/30*100:.1f}%")

    v_vert_t = [r.v_vert for r in results_truth]
    v_horiz_t = [r.v_horiz for r in results_truth]
    horiz_err_t = [r.horiz_err for r in results_truth]
    tilt_t = [r.tilt for r in results_truth]
    max_gimbal_t = [r.max_gimbal for r in results_truth]

    print(f"\n--- COMPARISON TABLE ---")
    print(f"{'Metric':<20} {'truth Mean':>12} {'mekf Mean':>12} {'Diff':>10}")
    print("-"*55)
    print(f"{'v_vert [m/s]':<20} {np.mean(v_vert_t):>12.3f} {np.mean(v_vert_vals):>12.3f} {np.mean(v_vert_vals)-np.mean(v_vert_t):>+10.3f}")
    print(f"{'v_horiz [m/s]':<20} {np.mean(v_horiz_t):>12.3f} {np.mean(v_horiz_vals):>12.3f} {np.mean(v_horiz_vals)-np.mean(v_horiz_t):>+10.3f}")
    print(f"{'horiz_err [m]':<20} {np.mean(horiz_err_t):>12.3f} {np.mean(horiz_err_vals):>12.3f} {np.mean(horiz_err_vals)-np.mean(horiz_err_t):>+10.3f}")
    print(f"{'tilt [deg]':<20} {np.mean(tilt_t):>12.3f} {np.mean(tilt_vals):>12.3f} {np.mean(tilt_vals)-np.mean(tilt_t):>+10.3f}")
    print(f"{'max_gimbal [deg]':<20} {np.mean(max_gimbal_t):>12.3f} {np.mean(max_gimbal_vals):>12.3f} {np.mean(max_gimbal_vals)-np.mean(max_gimbal_t):>+10.3f}")

    return results, results_truth


if __name__ == "__main__":
    run_comparison()