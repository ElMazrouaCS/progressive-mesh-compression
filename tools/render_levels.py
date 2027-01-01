"""Render a few decoding stages of a .pmc stream side by side (static PNG).

Useful for documentation when no OpenGL window is available.

    python tools/render_levels.py out/fandisk.pmc -o docs/images/fandisk_levels.png
    python tools/render_levels.py out/fandisk.pmc --levels 0 6 12 20 --elev 25 --azim -60
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from view_pmc import BASE_COLOR, NEW_COLOR, build_snapshots  # noqa: E402


def shade(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, light=(0.3, 0.4, 1.0)) -> np.ndarray:
    """Simple two-sided Lambert shading of per-face colors."""
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.asarray(light, dtype=float)
    lam = np.abs(n @ (light / np.linalg.norm(light)))
    return np.clip(colors * (0.35 + 0.65 * lam[:, None]), 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stream", help=".pmc file produced by main.py")
    parser.add_argument("-o", "--output", default="levels.png")
    parser.add_argument("--levels", type=int, nargs="+", help="levels to show (default: 4 evenly spaced)")
    parser.add_argument("--elev", type=float, default=20.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    parser.add_argument("--highlight", action="store_true",
                        help="color the faces created or edited at each shown level")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with open(args.stream, "rb") as f:
        snaps = build_snapshots(f.read())
    last = len(snaps) - 1
    levels = args.levels or sorted({0, last // 4, last // 2, last})
    total_bits = snaps[-1].bits
    n_total = len(snaps[-1].vertices)

    pts = snaps[-1].vertices
    center = (pts.min(axis=0) + pts.max(axis=0)) / 2
    half = (pts.max(axis=0) - pts.min(axis=0)).max() / 2

    fig = plt.figure(figsize=(3.2 * len(levels), 3.4))
    for k, lvl in enumerate(levels):
        s = snaps[min(lvl, last)]
        colors = np.tile(BASE_COLOR, (len(s.faces), 1))
        if args.highlight:
            colors[s.new] = NEW_COLOR
        ax = fig.add_subplot(1, len(levels), k + 1, projection="3d")
        poly = Poly3DCollection(s.vertices[s.faces], facecolors=shade(s.vertices, s.faces, colors),
                                edgecolors=(0, 0, 0, 0.25), linewidths=0.15)
        ax.add_collection3d(poly)
        for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setter(c - 0.85 * half, c + 0.85 * half)
        ax.view_init(args.elev, args.azim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_title(f"level {s.level}: {len(s.vertices)} vertices\n"
                     f"{s.bits / 8 / 1024:.1f} KiB ({100 * s.bits / total_bits:.0f}% of stream, "
                     f"{s.bits / n_total:.1f} b/v)", fontsize=9, y=0.98)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.86, wspace=0)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"written: {args.output}")


if __name__ == "__main__":
    main()
