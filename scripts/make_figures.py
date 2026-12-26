#!/usr/bin/env python3
"""
Make the README / report figures from a Monte Carlo results file.

Reads runs/mc_mekf_100.jsonl (one JSON object per run, written by scripts/run_mc.py) and writes PNGs to docs/figures/:
  mc_touchdown.png  - speed vs horizontal error at touchdown, pass (green) / fail (red), with the limit box
  mc_histograms.png - histograms of touchdown speed, horizontal error and tilt with the pass limits
  mc_nees.png       - mean NEES per run against the expected value (filter consistency)
and prints a Markdown summary table (paste it into README.md).

Usage:  MPLBACKEND=Agg uv run python scripts/make_figures.py [--input runs/mc_mekf_100.jsonl] [--out docs/figures]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LIMITS = {"speed": 2.0, "horiz_err": 5.0, "tilt": 5.0}
LABELS = {"speed": "Touchdown speed [m/s]", "horiz_err": "Horizontal error [m]", "tilt": "Tilt at touchdown [deg]"}
GREEN, RED, GREY = "#2ca02c", "#d62728", "#7f7f7f"


def load(path: Path) -> list[dict]:
    runs = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                runs[int(r["seed"])] = r          # last entry per seed wins
    return [runs[k] for k in sorted(runs)]


def col(runs: list[dict], key: str) -> np.ndarray:
    return np.array([float(r.get(key, np.nan)) for r in runs])


def fig_touchdown(runs: list[dict], out: Path) -> None:
    sp, he, ok = col(runs, "speed"), col(runs, "horiz_err"), np.array([bool(r["passed"]) for r in runs])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.add_patch(plt.Rectangle((0, 0), LIMITS["horiz_err"], LIMITS["speed"], color=GREEN, alpha=0.08, lw=0))
    ax.scatter(he[ok], sp[ok], s=22, c=GREEN, label=f"pass ({ok.sum()})", zorder=3)
    ax.scatter(he[~ok], sp[~ok], s=40, c=RED, marker="x", label=f"fail ({(~ok).sum()})", zorder=4)
    for r in runs:
        if not r["passed"]:
            ax.annotate(str(r["seed"]), (r["horiz_err"], r["speed"]), fontsize=8, xytext=(4, 3),
                        textcoords="offset points", color=RED)
    ax.axvline(LIMITS["horiz_err"], color=GREY, ls="--", lw=1)
    ax.axhline(LIMITS["speed"], color=GREY, ls="--", lw=1)
    ax.set_xlabel(LABELS["horiz_err"])
    ax.set_ylabel(LABELS["speed"])
    ax.set_title(f"Monte Carlo touchdown, {len(runs)} runs (MEKF navigation + dispersions)")
    # Keep the plot readable if one run is far outside: log axes when the spread is large
    if np.nanmax(sp) > 8 * LIMITS["speed"] or np.nanmax(he) > 8 * LIMITS["horiz_err"]:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "mc_touchdown.png", dpi=150)
    plt.close(fig)


def fig_histograms(runs: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, key in zip(axes, ["speed", "horiz_err", "tilt"]):
        v = col(runs, key)
        lim = LIMITS[key]
        hi = max(np.nanpercentile(v, 98) * 1.2, lim * 1.5)
        clipped = np.clip(v, 0, hi)
        ax.hist(clipped[v <= lim], bins=25, range=(0, hi), color=GREEN, alpha=0.8, label="within limit")
        ax.hist(clipped[v > lim], bins=25, range=(0, hi), color=RED, alpha=0.8, label="over limit")
        ax.axvline(lim, color="k", ls="--", lw=1)
        ax.set_xlabel(LABELS[key] + (" (last bin includes larger values)" if np.nanmax(v) > hi else ""), fontsize=9)
        ax.set_ylabel("runs")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Touchdown statistics (dashed line = pass limit)")
    fig.tight_layout()
    fig.savefig(out / "mc_histograms.png", dpi=150)
    plt.close(fig)


def fig_nees(runs: list[dict], out: Path, dof: int) -> None:
    v = col(runs, "mean_nees")
    if np.all(np.isnan(v)):
        return
    seeds = np.array([r["seed"] for r in runs])
    ok = np.array([bool(r["passed"]) for r in runs])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.scatter(seeds[ok], v[ok], s=18, c=GREEN, label="pass")
    ax.scatter(seeds[~ok], v[~ok], s=30, c=RED, marker="x", label="fail")
    ax.axhline(dof, color="k", ls="--", lw=1, label=f"expected = {dof} (consistent filter)")
    ax.axhline(np.nanmean(v), color=GREY, lw=1, label=f"mean = {np.nanmean(v):.2f}")
    ax.set_xlabel("Monte Carlo seed")
    ax.set_ylabel("mean NEES (t ≥ 5 s)")
    ax.set_title("Navigation filter consistency per run")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "mc_nees.png", dpi=150)
    plt.close(fig)


def summary(runs: list[dict]) -> str:
    ok = np.array([bool(r["passed"]) for r in runs])
    rows = ["| Metric | Mean | 95th pct | Max | Limit |", "|---|---|---|---|---|"]
    for key, name, unit in [("speed", "Touchdown speed", "m/s"), ("horiz_err", "Horizontal error", "m"),
                            ("tilt", "Tilt", "deg"), ("max_gimbal", "Max gimbal", "deg"),
                            ("fuel_used", "Fuel used", "kg"), ("mean_nees", "Mean NEES", "-")]:
        v = col(runs, key)
        if np.all(np.isnan(v)):
            continue
        lim = f"{LIMITS[key]:g} {unit}" if key in LIMITS else ""
        rows.append(f"| {name} [{unit}] | {np.nanmean(v):.2f} | {np.nanpercentile(v, 95):.2f} | {np.nanmax(v):.2f} | {lim} |")
    failed = ", ".join(str(r["seed"]) for r in runs if not r["passed"]) or "none"
    head = f"**{ok.sum()}/{len(runs)} landings passed ({100 * ok.mean():.0f} %).** Failed seeds: {failed}.\n\n"
    return head + "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--input", default="runs/mc_mekf_100.jsonl")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--nees-dof", type=int, default=9, help="dof of the NEES stored per run (pos, vel, att = 9)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load(Path(a.input))
    fig_touchdown(runs, out)
    fig_histograms(runs, out)
    fig_nees(runs, out, a.nees_dof)
    print(summary(runs))
    print(f"\nFigures written to {out}/: mc_touchdown.png, mc_histograms.png, mc_nees.png")


if __name__ == "__main__":
    main()
