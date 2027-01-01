"""Animated GIF of a .pmc stream being decoded, with a "bytes received" bar.

    python tools/make_demo_gif.py out/armadillo.pmc -o docs/images/armadillo.gif
    python tools/make_demo_gif.py out/fandisk.pmc --azim -50 --elev 30 --up z

Each frame shows the mesh after one more level of the stream.
"""
from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from view_pmc import build_snapshots  # noqa: E402

ACCENT = np.array([0.36, 0.56, 0.86])
TEXT = "#1f2933"
MUTED = "#7b8794"


def shaded_colors(tri: np.ndarray, base: np.ndarray) -> np.ndarray:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([0.35, -0.75, 0.55])
    lam = np.abs(n @ (light / np.linalg.norm(light)))
    return np.clip(np.outer(0.28 + 0.72 * lam, base), 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stream", help=".pmc file produced by main.py")
    parser.add_argument("-o", "--output", default="decode.gif")
    parser.add_argument("--elev", type=float, default=8.0)
    parser.add_argument("--azim", type=float, default=-90.0, help="starting azimuth (degrees)")
    parser.add_argument("--spin", type=float, default=50.0, help="total rotation over the animation (degrees)")
    parser.add_argument("--up", choices=("y", "z"), default="y", help="up axis of the model")
    parser.add_argument("--zoom", type=float, default=0.72, help="smaller = bigger model")
    parser.add_argument("--name", help="model name shown on the frames")
    parser.add_argument("--size", type=int, default=560, help="frame width in pixels")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image

    with open(args.stream, "rb") as f:
        snaps = build_snapshots(f.read())
    name = args.name or os.path.splitext(os.path.basename(args.stream))[0]
    axes_order = [0, 2, 1] if args.up == "y" else [0, 1, 2]
    final = snaps[-1].vertices[:, axes_order]
    center = (final.min(0) + final.max(0)) / 2
    half = (final.max(0) - final.min(0)).max() / 2 * args.zoom
    total_bytes = snaps[-1].bits / 8
    n_total = len(snaps[-1].vertices)

    dpi = 100
    w = args.size / dpi
    frames, durations = [], []
    for k, s in enumerate(snaps):
        v = s.vertices[:, axes_order]
        tri = v[s.faces]
        fig = plt.figure(figsize=(w, w * 1.08), dpi=dpi, facecolor="white")
        ax = fig.add_axes([0, 0.13, 1, 0.75], projection="3d")
        edge_alpha = float(np.clip(1.5 - np.log10(max(len(s.faces), 1)) / 3, 0.0, 0.5))
        ax.add_collection3d(Poly3DCollection(tri, facecolors=shaded_colors(tri, ACCENT),
                                             edgecolors=(0.1, 0.15, 0.25, edge_alpha),
                                             linewidths=0.4 if edge_alpha > 0.02 else 0))
        for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setter(c - half, c + half)
        ax.view_init(args.elev, args.azim + args.spin * k / max(len(snaps) - 1, 1))
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()

        received = s.bits / 8
        frac = received / total_bytes
        fig.text(0.06, 0.95, name, fontsize=15, weight="bold", color=TEXT)
        fig.text(0.06, 0.905, f"level {s.level}/{len(snaps) - 1}  ·  {len(s.vertices):,} / {n_total:,} vertices",
                 fontsize=9.5, color=MUTED)
        bar = fig.add_axes([0.06, 0.075, 0.88, 0.035])
        bar.set_xlim(0, 1)
        bar.set_ylim(0, 1)
        bar.axis("off")
        bar.add_patch(Rectangle((0, 0), 1, 1, color="#e4e7eb", lw=0))
        bar.add_patch(Rectangle((0, 0), max(frac, 0.006), 1, color=ACCENT, lw=0))
        fig.text(0.06, 0.025, f"{received / 1024:,.1f} KB received", fontsize=9.5, color=TEXT)
        fig.text(0.94, 0.025, f"{100 * frac:.0f}% of {total_bytes / 1024:,.0f} KB", fontsize=9.5,
                 color=MUTED, ha="right")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
        durations.append(2600 if k == len(snaps) - 1 else (900 if k == 0 else 380))

    palette = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    palette[0].save(args.output, save_all=True, append_images=palette[1:], duration=durations, loop=0, optimize=False)
    print(f"written: {args.output} ({len(frames)} frames, {os.path.getsize(args.output) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
