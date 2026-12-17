import dataclasses
import sys

import numpy as np

sys.path.insert(0, "walkthrough")
from step_11_mekf import compute_metrics, generate_sensor_data

from rlv_gnc.core.config import load_config
from rlv_gnc.core.quaternion import quat_mul, quat_normalize
from rlv_gnc.navigation.mekf15 import create_mekf15
from rlv_gnc.simulation.landing_sim import simulate_landing

P0 = np.diag([10.0]*3 + [1.0]*3 + [np.deg2rad(1.0)**2]*3 + [1e-4]*3 + [1e-6]*3)
CONJ = np.array([1.0, -1.0, -1.0, -1.0])

def dedupe(L):
    t = np.asarray(L["t"])
    keep = np.concatenate(([True], np.diff(t) > 1e-9))
    out = {}
    for k, v in L.items():
        try:
            arr = np.asarray(v)
            out[k] = arr[keep] if arr.shape[:1] == t.shape else v
        except Exception:
            out[k] = v
    return out

def run_filter(imu, gnss, radar, bh, L, filt_cfg, init_scale, seed):
    mekf = create_mekf15(filt_cfg)
    rng = np.random.default_rng(seed + 1000)
    dx0 = init_scale * rng.multivariate_normal(np.zeros(15), P0)
    _, ba_t, bg_t = bh[0]
    dq = quat_normalize(np.array([1.0, *(0.5 * dx0[6:9])]))
    q0 = quat_normalize(quat_mul(L["q"][0], dq * CONJ))
    st = mekf.initialize(L["r_I"][0] - dx0[0:3], L["v_I"][0] - dx0[3:6], q0, P0=P0.copy(),
                         b_a=ba_t - dx0[9:12], b_g=bg_t - dx0[12:15])
    gd = {m.t: m for m in gnss}
    rd = {m.t: m for m in radar}
    H = {k: [] for k in ("t", "r", "v", "q", "ba", "bg", "P")}
    for k in range(1, len(imu)):
        dt = imu[k].t - imu[k-1].t
        st = mekf.predict(st, imu[k-1].accel, imu[k-1].gyro, dt)  # start-of-interval sample
        t = imu[k].t
        if t in gd:
            st = mekf.update_gnss_pos(st, gd[t].pos)
            st = mekf.update_gnss_vel(st, gd[t].vel)
        if t in rd:
            st = mekf.update_radar(st, rd[t].altitude)
        for key, val in (("t", t), ("r", st.r_I), ("v", st.v_I), ("q", st.q_IB),
                         ("ba", st.b_a), ("bg", st.b_g), ("P", st.P)):
            H[key].append(np.copy(val))
    return [np.array(H[k]) for k in ("t", "r", "v", "q", "ba", "bg", "P")]

def max_err(out, L):
    t, r, v, q = out[:4]
    idx = np.searchsorted(L["t"], t - 1e-9)
    dr = np.abs(L["r_I"][idx] - r).max()
    dv = np.abs(L["v_I"][idx] - v).max()
    dth = max(2 * np.linalg.norm(quat_mul(q[i] * CONJ, L["q"][idx[i]])[1:]) for i in range(len(t)))
    return dr, dv, np.degrees(dth)

def show(tag, m):
    print(f"  {tag}: NEES {m['nees_mean']:6.1f} | pos {m['nees_pos_mean']:5.2f}  vel {m['nees_vel_mean']:5.2f}"
          f"  att {m['nees_att_mean']:5.2f}  ba {m['nees_ba_mean']:5.2f}  bg {m['nees_bg_mean']:5.2f}"
          f" | tilt rms {m['tilt_rms']:.3f} vs 1sig {m['mean_tilt_sigma']:.3f} deg")

cfg = load_config()
nom = cfg.sensors
zero = dataclasses.replace(nom, accel_noise=0.0, gyro_noise=0.0, accel_bias_rw=0.0, gyro_bias_rw=0.0,
                           gnss_pos_noise=0.0, gnss_vel_noise=0.0, radar_noise=0.0)
res = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
L = dedupe(res.truth_log)

imu, gnss, radar, bh = generate_sensor_data(L, zero, seed=0)
print("\nTEST A: perfect sensors, zero initial error (must stay ~0)")
print("  max |error|  pos %.2e m   vel %.2e m/s   att %.2e deg" % max_err(run_filter(imu, gnss, radar, bh, L, nom, 0.0, 0), L))

print("\nTEST B: perfect sensors, initial error from P0 (expect NEES <= 15; blocks <= 3)")
for s in range(10):
    show(f"seed {s}", compute_metrics(*run_filter(imu, gnss, radar, bh, L, nom, 1.0, s), L, nom, bh))

print("\nTEST C: nominal noisy sensors, timing fixed (compare with NEES 60 before)")
for s in range(10):
    imu, gnss, radar, bh = generate_sensor_data(L, nom, seed=s)
    show(f"seed {s}", compute_metrics(*run_filter(imu, gnss, radar, bh, L, nom, 1.0, s), L, nom, bh))
