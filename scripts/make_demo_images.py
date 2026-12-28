#!/usr/bin/env python
"""
Render the demo images for the README.

- docs/figures/demo_seed0.png  - seed 0 (PASS), last animation frame, 1500x880
- docs/figures/demo_seed95.png - seed 95 (hardest case), last animation frame, 1500x880
- docs/figures/demo.gif        - seed 0, every 2nd animation frame, 6 fps, < 8 MB

Each run uses run_single_mc (the exact same code path as scripts/demo.py) with
nav="mekf", then src/rlv_gnc/viz/landing_view.build_figure. No simulation changes.

Static PNG export goes through plotly's write_image (kaleido engine). plotly 7.2
sends a 'headers' kopts that kaleido 1.0.0 rejects, so we disable it here.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import imageio
import plotly

# kaleido 1.0.0 rejects the 'headers' kopts plotly 7.2 sends by default
plotly.io.defaults.headers = None

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))  # run_mc lives next to this script

from run_mc import run_single_mc  # noqa: E402
from rlv_gnc.viz.adapter import result_to_view_data  # noqa: E402
from rlv_gnc.viz.landing_view import build_figure  # noqa: E402

FIGS = REPO / "docs" / "figures"
FRAMES = REPO / "runs" / "demo_frames"
WIDTH, HEIGHT = 1500, 880
MAX_GIF_MB = 8.0


def export_image(fig, path: Path, width: int, height: int) -> None:
    """Render fig (with the last-applied animation frame applied) to a PNG file."""
    fig.write_image(str(path), width=width, height=height)


def apply_frame(fig, frame) -> None:
    """Overwrite this figure's animated traces with one animation frame's data (in place)."""
    for idx, trace in zip(frame.traces, frame.data):
        target = fig.data[idx]
        kw = {"x": trace.x, "y": trace.y}
        if getattr(trace, "z", None) is not None:
            kw["z"] = trace.z
        target.update(**kw)


def view_data(seed: int):
    result = run_single_mc(seed=seed, return_full_result=True)
    data = result_to_view_data(result, seed, "mekf")
    print(f"  seed {seed}: {'PASS' if result.passed else 'FAIL'}")
    return result, data


def save_last_frame_png(seed: int) -> Path:
    result, data = view_data(seed)
    fig = build_figure(data)
    apply_frame(fig, fig.frames[-1])
    out = FIGS / f"demo_seed{seed}.png"
    export_image(fig, out, WIDTH, HEIGHT)
    size_mb = out.stat().st_size / 1e6
    print(f"  wrote {out} ({size_mb:.2f} MB)  verdict={'PASS' if result.passed else 'FAIL'}")
    return out


def save_gif(seed: int) -> Path:
    result, data = view_data(seed)
    fig = build_figure(data)
    frames = fig.frames
    out = FIGS / "demo.gif"

    def export(step: int, width: int, height: int) -> list[Path]:
        FRAMES.mkdir(parents=True, exist_ok=True)
        paths = []
        for i in range(0, len(frames), step):
            apply_frame(fig, frames[i])
            p = FRAMES / f"frame_{i:04d}.png"
            export_image(fig, p, width, height)
            paths.append(p)
        return paths

    def build_gif(paths: list[Path]) -> None:
        images = [imageio.imread(p) for p in paths]
        imageio.mimsave(str(out), images, fps=6)

    # Try every 2nd frame at a smaller width first (faster renders, smaller GIF);
    # fall back to every 3rd frame (and smaller width) if the GIF is still over 8 MB.
    attempts = [
        (2, 1100, round(HEIGHT * 1100 / WIDTH)),
        (3, 1100, round(HEIGHT * 1100 / WIDTH)),
        (3, 900, round(HEIGHT * 900 / WIDTH)),
    ]
    size_mb = 0.0
    for step, width, height in attempts:
        paths = export(step, width, height)
        build_gif(paths)
        size_mb = out.stat().st_size / 1e6
        print(f"  gif attempt step={step} {width}x{height}: {size_mb:.2f} MB ({len(paths)} frames)")
        if size_mb <= MAX_GIF_MB:
            break
        for p in paths:
            p.unlink(missing_ok=True)

    shutil.rmtree(FRAMES, ignore_errors=True)
    print(f"  wrote {out} ({size_mb:.2f} MB)  verdict={'PASS' if result.passed else 'FAIL'}")
    return out


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    print("Rendering demo images (nav=mekf, via run_single_mc)...")
    save_last_frame_png(0)
    save_last_frame_png(95)
    save_gif(0)
    print("File sizes:")
    for name in ("demo_seed0.png", "demo_seed95.png", "demo.gif"):
        p = FIGS / name
        print(f"  {name}: {p.stat().st_size / 1e6:.2f} MB  {'OK' if p.exists() else 'MISSING'}")


if __name__ == "__main__":
    main()
