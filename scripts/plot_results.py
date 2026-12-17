#!/usr/bin/env python
"""
Plotting utilities for RLV GNC simulation results.
"""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_simulation(log, output_path: Path = None):
    """
    Create comprehensive plots from simulation log.

    Args:
        log: SimulationLog object
        output_path: Optional path to save HTML file
    """
    t = log.time
    true_state = log.true_state
    nav_state = log.nav_state

    # Create subplots
    fig = make_subplots(
        rows=5, cols=2,
        subplot_titles=(
            "Altitude", "Downrange",
            "Velocity (UEN)", "Speed",
            "Attitude (Quaternion)", "Tilt Angle",
            "Thrust Command vs Actual", "Gimbal Commands",
            "Position Error (Nav - True)", "Velocity Error (Nav - True)"
        ),
        vertical_spacing=0.08,
        specs=[
            [{"secondary_y": False}, {"secondary_y": False}],
            [{"secondary_y": False}, {"secondary_y": False}],
            [{"secondary_y": False}, {"secondary_y": False}],
            [{"secondary_y": False}, {"secondary_y": False}],
            [{"secondary_y": False}, {"secondary_y": False}],
        ]
    )

    # 1. Altitude
    fig.add_trace(
        go.Scatter(x=t, y=true_state[:, 0], name="True", line=dict(color="blue")),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=t, y=nav_state[:, 0], name="Nav", line=dict(color="red", dash="dash")),
        row=1, col=1
    )
    if log.ref_position.size > 0:
        fig.add_trace(
            go.Scatter(x=t, y=log.ref_position[:, 0], name="Ref", line=dict(color="green", dash="dot")),
            row=1, col=1
        )

    # 2. Downrange
    downrange_true = np.sqrt(true_state[:, 1]**2 + true_state[:, 2]**2)
    downrange_nav = np.sqrt(nav_state[:, 1]**2 + nav_state[:, 2]**2)
    fig.add_trace(
        go.Scatter(x=t, y=downrange_true, name="True", line=dict(color="blue"), showlegend=False),
        row=1, col=2
    )
    fig.add_trace(
        go.Scatter(x=t, y=downrange_nav, name="Nav", line=dict(color="red", dash="dash"), showlegend=False),
        row=1, col=2
    )
    if log.ref_position.size > 0:
        downrange_ref = np.sqrt(log.ref_position[:, 1]**2 + log.ref_position[:, 2]**2)
        fig.add_trace(
            go.Scatter(x=t, y=downrange_ref, name="Ref", line=dict(color="green", dash="dot"), showlegend=False),
            row=1, col=2
        )

    # 3. Velocity (UEN)
    for i, label in enumerate(["Up", "East", "North"]):
        fig.add_trace(
            go.Scatter(x=t, y=true_state[:, 3+i], name=f"True {label}", line=dict(color=["blue", "orange", "green"][i])),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(x=t, y=nav_state[:, 3+i], name=f"Nav {label}", line=dict(color=["blue", "orange", "green"][i], dash="dash"), showlegend=(i==0)),
            row=2, col=1
        )

    # 4. Speed
    speed_true = np.linalg.norm(true_state[:, 3:6], axis=1)
    speed_nav = np.linalg.norm(nav_state[:, 3:6], axis=1)
    fig.add_trace(
        go.Scatter(x=t, y=speed_true, name="True", line=dict(color="blue"), showlegend=False),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(x=t, y=speed_nav, name="Nav", line=dict(color="red", dash="dash"), showlegend=False),
        row=2, col=2
    )

    # 5. Attitude (Quaternion)
    for i in range(4):
        fig.add_trace(
            go.Scatter(x=t, y=true_state[:, 6+i], name=f"q{i}", line=dict(color=["blue", "orange", "green", "red"][i])),
            row=3, col=1
        )

    # 6. Tilt Angle
    tilt = np.zeros(len(t))
    for i in range(len(t)):
        q = true_state[i, 6:10]
        # Body x-axis in inertial frame
        from rlv_gnc.core.quaternion import quat_to_dcm
        C_IB = quat_to_dcm(q)
        x_body_I = C_IB[:, 0]
        cos_tilt = np.clip(x_body_I[0], -1.0, 1.0)
        tilt[i] = np.degrees(np.arccos(cos_tilt))

    fig.add_trace(
        go.Scatter(x=t, y=tilt, name="Tilt", line=dict(color="purple")),
        row=3, col=2
    )

    # 7. Thrust
    fig.add_trace(
        go.Scatter(x=t, y=log.thrust_cmd * 100, name="Thrust Cmd [%]", line=dict(color="blue")),
        row=4, col=1
    )
    fig.add_trace(
        go.Scatter(x=t, y=log.thrust_actual / 1e3, name="Thrust Actual [kN]", line=dict(color="red")),
        row=4, col=1
    )
    if log.ref_thrust.size > 0:
        fig.add_trace(
            go.Scatter(x=t, y=log.ref_thrust / 1e3, name="Ref Thrust [kN]", line=dict(color="green", dash="dot")),
            row=4, col=1
        )

    # 8. Gimbal
    for i, label in enumerate(["Pitch", "Yaw", "Roll"]):
        fig.add_trace(
            go.Scatter(x=t, y=np.degrees(log.gimbal_cmd[:, i]), name=f"Cmd {label}", line=dict(color=["blue", "orange", "green"][i])),
            row=4, col=2
        )
        fig.add_trace(
            go.Scatter(x=t, y=np.degrees(log.gimbal_actual[:, i]), name=f"Act {label}", line=dict(color=["blue", "orange", "green"][i], dash="dash"), showlegend=False),
            row=4, col=2
        )

    # 9. Position Error
    pos_err = nav_state[:, 0:3] - true_state[:, 0:3]
    for i, label in enumerate(["Up", "East", "North"]):
        fig.add_trace(
            go.Scatter(x=t, y=pos_err[:, i], name=f"Pos Err {label}", line=dict(color=["blue", "orange", "green"][i])),
            row=5, col=1
        )

    # 10. Velocity Error
    vel_err = nav_state[:, 3:6] - true_state[:, 3:6]
    for i, label in enumerate(["Up", "East", "North"]):
        fig.add_trace(
            go.Scatter(x=t, y=vel_err[:, i], name=f"Vel Err {label}", line=dict(color=["blue", "orange", "green"][i]), showlegend=False),
            row=5, col=2
        )

    # Update layout
    fig.update_layout(
        height=1200,
        title_text="RLV GNC Simulation Results",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Update y-axis labels
    fig.update_yaxes(title_text="Altitude [m]", row=1, col=1)
    fig.update_yaxes(title_text="Downrange [m]", row=1, col=2)
    fig.update_yaxes(title_text="Velocity [m/s]", row=2, col=1)
    fig.update_yaxes(title_text="Speed [m/s]", row=2, col=2)
    fig.update_yaxes(title_text="Quaternion", row=3, col=1)
    fig.update_yaxes(title_text="Tilt [deg]", row=3, col=2)
    fig.update_yaxes(title_text="Thrust [% / kN]", row=4, col=1)
    fig.update_yaxes(title_text="Gimbal [deg]", row=4, col=2)
    fig.update_yaxes(title_text="Pos Error [m]", row=5, col=1)
    fig.update_yaxes(title_text="Vel Error [m/s]", row=5, col=2)

    for i in range(1, 6):
        fig.update_xaxes(title_text="Time [s]", row=i, col=1)
        fig.update_xaxes(title_text="Time [s]", row=i, col=2)

    if output_path:
        fig.write_html(str(output_path))
        print(f"Plot saved to: {output_path}")

    return fig


def plot_monte_carlo(h5_path: Path, output_path: Path = None):
    """
    Create Monte Carlo analysis plots.

    Args:
        h5_path: Path to HDF5 results file
        output_path: Optional path to save HTML file
    """
    import h5py

    with h5py.File(h5_path, "r") as f:
        tilt = f["scalar/touchdown_tilt_deg"][:]
        downrange = f["scalar/downrange_error"][:]
        speed = f["scalar/speed"][:]
        fuel = f["scalar/fuel_used_kg"][:]
        success = f["scalar/solver_success"][:]
        pos = f["scalar/touchdown_pos"][:]
        vel = f["scalar/touchdown_vel"][:]

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=(
            "Touchdown Tilt Distribution", "Downrange Error Distribution",
            "Touchdown Speed Distribution", "Fuel Used Distribution",
            "Touchdown Position (XY)", "Success Rate"
        )
    )

    # Tilt histogram
    fig.add_trace(
        go.Histogram(x=tilt, nbinsx=30, name="Tilt", marker_color="blue"),
        row=1, col=1
    )

    # Downrange histogram
    fig.add_trace(
        go.Histogram(x=downrange, nbinsx=30, name="Downrange", marker_color="orange"),
        row=1, col=2
    )

    # Speed histogram
    fig.add_trace(
        go.Histogram(x=speed, nbinsx=30, name="Speed", marker_color="green"),
        row=1, col=3
    )

    # Fuel histogram
    fig.add_trace(
        go.Histogram(x=fuel, nbinsx=30, name="Fuel", marker_color="red"),
        row=2, col=1
    )

    # Touchdown position scatter
    fig.add_trace(
        go.Scatter(x=pos[:, 1], y=pos[:, 2], mode="markers",
                   marker=dict(color=tilt, colorscale="Viridis", size=5, showscale=True),
                   name="Touchdown"),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=15, color="red", symbol="star"),
                   name="Target"),
        row=2, col=2
    )

    # Success rate
    success_rate = 100 * np.mean(success)
    fig.add_trace(
        go.Bar(x=["Success", "Failure"], y=[success_rate, 100-success_rate],
               marker_color=["green", "red"], name="Success Rate"),
        row=2, col=3
    )

    fig.update_layout(height=800, title_text="Monte Carlo Analysis", showlegend=False)

    if output_path:
        fig.write_html(str(output_path))
        print(f"MC plot saved to: {output_path}")

    return fig


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.suffix == ".npz":
            data = np.load(path)
            # Create a mock log object
            class MockLog:
                def __init__(self, data):
                    self.time = data["time"]
                    self.true_state = data["true_state"]
                    self.nav_state = data["nav_state"]
                    self.thrust_cmd = data["thrust_cmd"]
                    self.gimbal_cmd = data["gimbal_cmd"]
                    self.thrust_actual = data["thrust_actual"]
                    self.gimbal_actual = data["gimbal_actual"]
                    self.ref_position = data["ref_position"]
                    self.ref_velocity = data["ref_velocity"]
                    self.ref_quaternion = data["ref_quaternion"]
                    self.ref_thrust = data["ref_thrust"]
            log = MockLog(data)
            plot_simulation(log, path.with_suffix(".html"))
        elif path.suffix == ".h5":
            plot_monte_carlo(path, path.with_suffix(".html"))