#!/usr/bin/env python
"""
Single-run landing viewer.

Runs one landing simulation and produces an interactive HTML file using Plotly.
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rlv_gnc.core.config import load_config
from rlv_gnc.simulation.landing_sim import simulate_landing
from rlv_gnc.viz.adapter import result_to_view_data
from rlv_gnc.viz.landing_view import save_html


def main():
    parser = argparse.ArgumentParser(
        description="Run a single landing and open interactive HTML viewer"
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument(
        "--nav", choices=["truth", "mekf"], default="mekf",
        help="Navigation mode (default: mekf)"
    )
    parser.add_argument(
        "--no-open", action="store_true", help="Do not open the HTML in browser"
    )
    args = parser.parse_args()

    print(f"Running seed={args.seed}, nav={args.nav}...")
    cfg = load_config()

    result = simulate_landing(
        cfg,
        seed=args.seed,
        truth_log=True,
        truth_log_hz=100.0,
        nav=args.nav,
        verbose=False,
    )

    # Build data dict for landing_view
    data = result_to_view_data(result, args.seed, args.nav)

    # Output path
    out_dir = Path(__file__).parent.parent / "runs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"demo_seed{args.seed}.html"

    # Save HTML
    save_html(data, str(out_path))
    print(f"Saved: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    # Print title (verdict)
    if data['passed']:
        title = f"Seed {args.seed} | nav={args.nav} | PASS"
    else:
        reasons = ", ".join(data['failed']) or "criteria not met"
        title = f"Seed {args.seed} | nav={args.nav} | FAIL: {reasons}"
    print(f"Title: {title}")

    if not args.no_open:
        print("Opening in browser...")
        webbrowser.open(f"file://{out_path.absolute()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())