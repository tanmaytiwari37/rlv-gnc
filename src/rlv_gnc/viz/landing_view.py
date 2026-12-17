"""
Interactive landing viewer (Plotly).

Builds ONE self-contained HTML figure for one landing run:
  - left: 3-D view of reference path, true path and MEKF path, the landing pad, and an animated rocket
    (body x-axis line plus exhaust plume) with Play button and time slider;
  - right: six time panels (altitude, speed, tilt, throttle/thrust, gimbal, navigation error with 3-sigma band),
    each with a moving time cursor and a vertical line at the gate time t_f;
  - title: seed, nav mode and the PASS/FAIL verdict with the failed criteria.

This module does NOT run any simulation. It only draws plain numpy arrays passed in a dict, so it can be
tested on its own and reused by scripts/demo.py and the Streamlit app.

Frames and conventions (same as the simulator, see CLAUDE.md):
  - inertial frame UEN: x Up, y East, z North;
  - quaternion q = q_I<-B, Hamilton, scalar-first; body x-axis = nose; engine at -l_T along body x.
  Plot axes are (East, North, Up) so that "up" is vertical on screen.

Input dict `data` (all arrays numpy; N = samples of that block):
  seed: int | None              nav: str ("truth" or "mekf")
  passed: bool                  failed: list[str]   e.g. ["speed 17.1 m/s > 2", "tilt 30.7 deg > 5"]
  t_f: float                    gate time (end of the LCvx reference)
  ref:   {"t": (N,), "r": (N,3)}
  truth: {"t": (N,), "r": (N,3), "v": (N,3), "q": (N,4)}
  est:   {"t": (N,), "r": (N,3), "sigma_pos": (N,)}            optional (absent for nav="truth")
  ctrl:  {"t": (N,), "throttle": (N,), "thrust_kN": (N,), "gimbal_deg": (N,2),
          "tilt_ref": (N,), "tilt_cmd": (N,), "tilt_act": (N,)} tilt in degrees
Optional: "limits": {"speed": 2.0, "horiz": 5.0, "tilt": 5.0}, "pad_radius": 5.0
"""
from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Colours (colour-blind safe, readable on white)
C_REF = "#7f7f7f"      # grey dashed
C_TRUE = "#1f77b4"     # blue
C_EST = "#ff7f0e"      # orange
C_ROCKET = "#222222"
C_PLUME = "#d62728"    # red
C_PAD = "#2ca02c"      # green
C_GATE = "#9467bd"     # purple


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """C_IB from q = q_I<-B (Hamilton, scalar-first): C = (q0^2 - qv.qv) I + 2 qv qv^T + 2 q0 [qv x]."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    q0, qv = q[0], q[1:]
    qx = np.array([[0.0, -qv[2], qv[1]], [qv[2], 0.0, -qv[0]], [-qv[1], qv[0], 0.0]])
    return (q0 * q0 - qv @ qv) * np.eye(3) + 2.0 * np.outer(qv, qv) + 2.0 * q0 * qx


def _enu(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UEN (x Up, y East, z North) -> plot coordinates (East, North, Up)."""
    r = np.atleast_2d(r)
    return r[:, 1], r[:, 2], r[:, 0]


def _rocket_segments(r: np.ndarray, q: np.ndarray, throttle: float, scale: float,
                     length: float = 20.0) -> tuple[list[float], list[float], list[float],
                                                    list[float], list[float], list[float]]:
    """Body line (tail -> nose) and exhaust plume (tail -> behind tail), in plot coordinates."""
    b = quat_to_dcm(q)[:, 0]                      # body x-axis in UEN
    half = 0.5 * length * scale
    tail, nose = r - half * b, r + half * b
    plume_len = (0.3 + 0.7 * float(np.clip(throttle, 0.0, 1.0))) * 0.6 * length * scale
    plume_end = tail - plume_len * b
    bx, by, bz = _enu(np.vstack([tail, nose]))
    px, py, pz = _enu(np.vstack([tail, plume_end]))
    return list(bx), list(by), list(bz), list(px), list(py), list(pz)


def _interp_rows(t_src: np.ndarray, y_src: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation of each column of y_src at time t (clamped at the ends)."""
    y_src = np.asarray(y_src, dtype=float)
    if y_src.ndim == 1:
        return np.interp(t, t_src, y_src)
    return np.array([np.interp(t, t_src, y_src[:, j]) for j in range(y_src.shape[1])])


def _nearest_quat(t_src: np.ndarray, q_src: np.ndarray, t: float) -> np.ndarray:
    """Nearest-sample quaternion (no slerp needed at 10 Hz for display)."""
    i = int(np.clip(np.searchsorted(t_src, t), 0, len(t_src) - 1))
    return q_src[i]


def _title(data: dict[str, Any]) -> str:
    seed = data.get("seed")
    head = f"Seed {seed} | nav={data.get('nav', '?')}" if seed is not None else f"Custom run | nav={data.get('nav', '?')}"
    if data.get("passed"):
        return f"{head} | <b><span style='color:{C_PAD}'>PASS</span></b>"
    reasons = ", ".join(data.get("failed", [])) or "criteria not met"
    return f"{head} | <b><span style='color:{C_PLUME}'>FAIL</span></b>: {reasons}"


def build_figure(data: dict[str, Any], frame_hz: float = 2.0, rocket_scale: float = 3.0) -> go.Figure:
    """Build the interactive landing figure. See the module docstring for the `data` format.

    Args:
        data: plain arrays describing one run.
        frame_hz: animation frames per second of simulated time.
        rocket_scale: the rocket is drawn this many times larger than real (20 m) so it is visible
            next to a ~1 km trajectory; noted in the legend.
    """
    ref, tru, ctrl = data["ref"], data["truth"], data["ctrl"]
    est = data.get("est")
    t_f = float(data.get("t_f", np.nan))
    lim = {"speed": 2.0, "horiz": 5.0, "tilt": 5.0, **data.get("limits", {})}
    pad_r = float(data.get("pad_radius", 5.0))

    fig = make_subplots(
        rows=3, cols=3,
        specs=[[{"type": "scene", "rowspan": 3}, {}, {}],
               [None, {}, {}],
               [None, {}, {}]],
        column_widths=[0.46, 0.27, 0.27],
        horizontal_spacing=0.06, vertical_spacing=0.09,
        subplot_titles=("", "Altitude [m]", "Speed [m/s]",
                        "Tilt [deg]", "Throttle [-] / thrust [MN]",
                        "Gimbal [deg]", "Nav position error [m] (3σ band)"),
    )

    # ---------------- 3-D panel ----------------
    x, y, z = _enu(ref["r"])
    fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", name="reference (LCvx)",
                               line=dict(color=C_REF, width=4, dash="dash")), row=1, col=1)
    x, y, z = _enu(tru["r"])
    fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", name="true path",
                               line=dict(color=C_TRUE, width=5)), row=1, col=1)
    if est is not None:
        x, y, z = _enu(est["r"])
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", name="MEKF estimate",
                                   line=dict(color=C_EST, width=3)), row=1, col=1)
    ang = np.linspace(0.0, 2.0 * np.pi, 60)
    fig.add_trace(go.Scatter3d(x=pad_r * np.cos(ang), y=pad_r * np.sin(ang), z=np.zeros_like(ang),
                               mode="lines", name=f"pad (r = {pad_r:g} m)",
                               line=dict(color=C_PAD, width=6)), row=1, col=1)

    # animated rocket: two traces whose indices we remember
    t_anim = np.arange(tru["t"][0], tru["t"][-1] + 1e-9, 1.0 / frame_hz)
    if t_anim[-1] < tru["t"][-1]:
        t_anim = np.append(t_anim, tru["t"][-1])

    def rocket_at(t: float):
        r = _interp_rows(tru["t"], tru["r"], t)
        q = _nearest_quat(tru["t"], tru["q"], t)
        thr = float(np.interp(t, ctrl["t"], ctrl["throttle"]))
        return _rocket_segments(r, q, thr, rocket_scale)

    bx, by, bz, px, py, pz = rocket_at(t_anim[0])
    i_body = len(fig.data)
    fig.add_trace(go.Scatter3d(x=bx, y=by, z=bz, mode="lines", name=f"rocket (drawn {rocket_scale:g}× size)",
                               line=dict(color=C_ROCKET, width=9)), row=1, col=1)
    i_plume = len(fig.data)
    fig.add_trace(go.Scatter3d(x=px, y=py, z=pz, mode="lines", name="engine plume",
                               line=dict(color=C_PLUME, width=7)), row=1, col=1)

    # ---------------- time panels ----------------
    speed = np.linalg.norm(tru["v"], axis=1)
    panels = [  # (row, col) of each panel, used for cursor and gate lines
        (1, 2), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3)]

    def line(t, yv, name, color, row, col, dash=None, show=False, width=2):
        fig.add_trace(go.Scatter(x=t, y=yv, mode="lines", name=name, showlegend=show,
                                 line=dict(color=color, dash=dash, width=width)), row=row, col=col)

    line(tru["t"], tru["r"][:, 0], "altitude", C_TRUE, 1, 2)
    line(tru["t"], speed, "speed", C_TRUE, 1, 3)
    line(ctrl["t"], ctrl["tilt_ref"], "tilt ref", C_REF, 2, 2, dash="dash")
    line(ctrl["t"], ctrl["tilt_cmd"], "tilt cmd", C_EST, 2, 2)
    line(ctrl["t"], ctrl["tilt_act"], "tilt actual", C_TRUE, 2, 2)
    line(ctrl["t"], ctrl["throttle"], "throttle", C_TRUE, 2, 3)
    line(ctrl["t"], np.asarray(ctrl["thrust_kN"]) / 1000.0, "thrust [MN]", C_PLUME, 2, 3)
    g = np.atleast_2d(np.asarray(ctrl["gimbal_deg"], dtype=float))
    if g.shape[0] != len(ctrl["t"]):
        g = g.T
    line(ctrl["t"], g[:, 0], "gimbal 1", C_TRUE, 3, 2)
    if g.shape[1] > 1:
        line(ctrl["t"], g[:, 1], "gimbal 2", C_EST, 3, 2)
    if est is not None:
        r_true_at_est = np.column_stack([np.interp(est["t"], tru["t"], tru["r"][:, j]) for j in range(3)])
        err = np.linalg.norm(est["r"] - r_true_at_est, axis=1)
        s3 = 3.0 * np.asarray(est["sigma_pos"], dtype=float)
        fig.add_trace(go.Scatter(x=np.concatenate([est["t"], est["t"][::-1]]),
                                 y=np.concatenate([s3, np.zeros_like(s3)]), fill="toself",
                                 fillcolor="rgba(255,127,14,0.18)", line=dict(width=0),
                                 name="3σ", showlegend=False, hoverinfo="skip"), row=3, col=3)
        line(est["t"], err, "nav error", C_EST, 3, 3)
    else:
        fig.add_annotation(text="nav = truth (no estimator)", showarrow=False,
                           xref="x6 domain", yref="y6 domain", x=0.5, y=0.5)

    # limit lines (horizontal) on tilt and speed panels
    t0, t1 = float(tru["t"][0]), float(tru["t"][-1])
    line([t0, t1], [lim["tilt"], lim["tilt"]], f"tilt limit {lim['tilt']:g}°", C_PLUME, 2, 2, dash="dot", width=1)
    line([t0, t1], [lim["speed"], lim["speed"]], f"speed limit {lim['speed']:g}", C_PLUME, 1, 3, dash="dot", width=1)

    # gate line t_f on every time panel (shapes do not animate, which is what we want)
    if np.isfinite(t_f):
        for k in range(1, 7):
            fig.add_vline(x=t_f, line=dict(color=C_GATE, width=1, dash="dot"),
                          row=panels[k - 1][0], col=panels[k - 1][1])
        fig.add_annotation(text="gate t_f", x=t_f, y=1.0, xref="x", yref="y domain",
                           showarrow=False, font=dict(color=C_GATE, size=10), yanchor="bottom")

    # moving time cursors: one 2-point vertical line per panel, y spanning the panel data range
    def yrange(row: int, col: int) -> tuple[float, float]:
        ys = []
        for tr in fig.data:
            if getattr(tr, "xaxis", None) is None or tr.type != "scatter":
                continue
            ax_idx = {(1, 2): "x", (1, 3): "x2", (2, 2): "x3", (2, 3): "x4", (3, 2): "x5", (3, 3): "x6"}[(row, col)]
            if tr.xaxis == ax_idx and tr.y is not None and len(tr.y):
                ys.append(np.asarray(tr.y, dtype=float))
        if not ys:
            return 0.0, 1.0
        allv = np.concatenate(ys)
        lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
        return (lo, hi) if hi > lo else (lo - 1.0, hi + 1.0)

    cursor_idx, cursor_y = [], []
    for (row, col) in panels:
        lo, hi = yrange(row, col)
        cursor_idx.append(len(fig.data))
        cursor_y.append([lo, hi])
        fig.add_trace(go.Scatter(x=[t_anim[0], t_anim[0]], y=[lo, hi], mode="lines", showlegend=False,
                                 hoverinfo="skip", line=dict(color="black", width=1)), row=row, col=col)

    # ---------------- animation frames ----------------
    frames = []
    for t in t_anim:
        bx, by, bz, px, py, pz = rocket_at(t)
        upd = [go.Scatter3d(x=bx, y=by, z=bz), go.Scatter3d(x=px, y=py, z=pz)]
        upd += [go.Scatter(x=[t, t], y=cy) for cy in cursor_y]
        frames.append(go.Frame(data=upd, traces=[i_body, i_plume] + cursor_idx, name=f"{t:.1f}"))
    fig.frames = frames

    steps = [dict(method="animate", label=f"{t:.0f}" if abs(t - round(t)) < 1e-6 else "",
                  args=[[f"{t:.1f}"], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                           transition=dict(duration=0))]) for t in t_anim]
    # 3-D axis ranges: symmetric horizontal box around the pad (so the pad is always in view),
    # vertical from ground to the highest point; vertical is NOT to the same scale as horizontal.
    all_r = [ref["r"], tru["r"]] + ([est["r"]] if est is not None else [])
    stack = np.vstack(all_r)
    h_half = max(25.0, 1.1 * float(np.max(np.abs(stack[:, 1:3]))))
    z_top = 1.05 * float(np.max(stack[:, 0]))
    fig.update_layout(
        title=dict(text=_title(data), x=0.01, y=0.985, font=dict(size=18)),
        height=880, template="plotly_white",
        legend=dict(x=0.0, y=1.045, orientation="h", font=dict(size=11)),
        margin=dict(l=10, r=10, t=95, b=110),
        scene=dict(xaxis=dict(title="East [m]", range=[-h_half, h_half]),
                   yaxis=dict(title="North [m]", range=[-h_half, h_half]),
                   zaxis=dict(title="Up [m]", range=[0.0, z_top]),
                   aspectmode="manual", aspectratio=dict(x=1.0, y=1.0, z=1.5),
                   camera=dict(eye=dict(x=1.7, y=-1.7, z=0.7))),
        updatemenus=[dict(type="buttons", x=0.0, y=-0.06, xanchor="left", yanchor="top", direction="left", buttons=[
            dict(label="▶ Play", method="animate",
                 args=[None, dict(frame=dict(duration=int(1000 / frame_hz / 2), redraw=True),
                                  fromcurrent=True, transition=dict(duration=0))]),
            dict(label="❚❚ Pause", method="animate",
                 args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
        sliders=[dict(x=0.12, y=-0.04, len=0.34, xanchor="left", yanchor="top",
                      currentvalue=dict(prefix="t = ", suffix=" s"), pad=dict(t=0, b=0), steps=steps)],
    )
    for k in range(1, 7):
        fig.update_xaxes(title_text="t [s]" if k >= 5 else None, row=panels[k - 1][0], col=panels[k - 1][1])
    return fig


def save_html(data: dict[str, Any], path: str, **kw: Any) -> str:
    """Build the figure and write a standalone HTML file (Plotly JS embedded from CDN). Returns the path."""
    fig = build_figure(data, **kw)
    fig.write_html(path, include_plotlyjs="cdn", auto_play=False)
    return path
