import numpy as np

from rlv_gnc.core.config import load_config
from rlv_gnc.core.quaternion import quat_mul
from rlv_gnc.simulation.landing_sim import simulate_landing

cfg = load_config()
res = simulate_landing(cfg, seed=0, truth_log=True, truth_log_hz=500.0)
L = res.truth_log
t, v, a, q, w = (np.asarray(L[k]) for k in ("t", "v_I", "a_I", "q", "omega_B"))

# Drop duplicate timestamps
keep = np.concatenate(([True], np.diff(t) > 1e-9))
t, v, a, q, w = t[keep], v[keep], a[keep], q[keep], w[keep]
print("t[0] =", t[0], " dt min/max =", np.diff(t).min(), np.diff(t).max())

# 1) Logged a_I vs central difference of logged v_I
a_fd = (v[2:] - v[:-2]) / (t[2:] - t[:-2])[:, None]
da = a[1:-1] - a_fd
print("a_I  RMS error [up, east, north] m/s^2:", np.sqrt(np.mean(da**2, axis=0)))
print("a_I  max error [up, east, north] m/s^2:", np.abs(da).max(axis=0))

# 2) Logged omega_B vs finite difference of logged q:  omega = 2 * vec(q* x qdot)
qc = q[1:-1] * np.array([1.0, -1.0, -1.0, -1.0])
qdot = (q[2:] - q[:-2]) / (t[2:] - t[:-2])[:, None]
w_fd = np.array([2.0 * quat_mul(qc[i], qdot[i])[1:] for i in range(len(qc))])
dw = w[1:-1] - w_fd
print("omega RMS error [x, y, z] rad/s:", np.sqrt(np.mean(dw**2, axis=0)))
print("omega max error [x, y, z] rad/s:", np.abs(dw).max(axis=0))
