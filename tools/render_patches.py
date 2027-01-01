"""Explain one refinement step in a single figure.

Left: the mesh at a given level, each face colored by its 4-color label
(gray = outside every patch, one color = one patch).
Right: the next level, where each patch has been replaced by the fan of
triangles around its reinserted vertex (same color as the patch).

    python tools/render_patches.py models/fandisk.obj --level 8 --elev 30 --azim -50 --up z
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from coloring import canonical_order, find_level_patches  # noqa: E402
from decoder import Decoder  # noqa: E402
from io_utils import read_obj  # noqa: E402
from levels import encode  # noqa: E402

PALETTE = np.array([
    [0.86, 0.88, 0.91],   # label 0: outside every patch
    [0.96, 0.62, 0.18],   # color 1
    [0.16, 0.66, 0.62],   # color 2
    [0.55, 0.42, 0.85],   # color 3
])


def shade(tri: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Two-sided Lambert shading of per-face colors."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([0.35, -0.75, 0.55])
    lam = np.abs(n @ (light / np.linalg.norm(light)))
    return np.clip(colors * (0.45 + 0.55 * lam)[:, None], 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="input .obj file")
    parser.add_argument("-o", "--output", default="patches.png")
    parser.add_argument("--level", type=int, default=8, help="level whose patches are shown")
    parser.add_argument("--elev", type=float, default=30.0)
    parser.add_argument("--azim", type=float, default=-50.0)
    parser.add_argument("--up", choices=("y", "z"), default="z", help="up axis of the model")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    pm = encode(*read_obj(args.model))
    if not 0 <= args.level < len(pm.levels):
        parser.error(f"--level must be between 0 and {len(pm.levels) - 1}")
    decoder = Decoder(pm)
    while decoder.level < args.level:
        decoder.step()

    axes_order = [0, 2, 1] if args.up == "y" else [0, 1, 2]

    def positions() -> np.ndarray:
        return pm.quantizer.dequantize(decoder.positions[: decoder.count])[:, axes_order]

    # before: faces in canonical order, colored by their label
    order = canonical_order(decoder.mesh)
    labels = pm.levels[args.level].labels
    before_v = positions()
    before_f = np.array([decoder.mesh.faces[fid] for fid in order])
    before_c = PALETTE[labels]
    label_of = dict(zip(order, labels))
    patches = find_level_patches(decoder.mesh, order, labels, 4, decoder.positions)
    patch_colors = [int(label_of[patch[0]]) for patch in patches]

    # after: each fan takes the color of the patch it replaces
    refinements = decoder.step()
    after_v = positions()
    face_ids = list(decoder.mesh.faces)
    row = {fid: i for i, fid in enumerate(face_ids)}
    after_f = np.array([decoder.mesh.faces[fid] for fid in face_ids])
    after_c = np.tile(PALETTE[0], (len(after_f), 1))
    for ref, color in zip(refinements, patch_colors):
        for fid, _, _ in ref.faces:
            after_c[row[fid]] = PALETTE[color]

    center = (after_v.min(0) + after_v.max(0)) / 2
    half = (after_v.max(0) - after_v.min(0)).max() / 2 * 0.7
    panels = [
        (before_v, before_f, before_c,
         f"Level {args.level}: {len(before_v)} vertices, {len(before_f)} faces\n"
         "each face gets a 2-bit label · one color = one patch"),
        (after_v, after_f, after_c,
         f"Level {args.level + 1}: {len(after_v)} vertices\n"
         f"{len(refinements)} vertices reinserted: each patch becomes a fan"),
    ]

    fig = plt.figure(figsize=(10, 4.6), dpi=150)
    for i, (v, f, c, title) in enumerate(panels):
        ax = fig.add_axes([0.5 * i, 0, 0.5, 0.86], projection="3d")
        tri = v[f]
        ax.add_collection3d(Poly3DCollection(tri, facecolors=shade(tri, c),
                                             edgecolors=(0.15, 0.18, 0.25, 0.55), linewidths=0.35))
        for setter, x in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setter(x - half, x + half)
        ax.view_init(args.elev, args.azim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        fig.text(0.25 + 0.5 * i, 0.95, title, ha="center", va="top", fontsize=10.5, color="#1f2933")
    fig.savefig(args.output, facecolor="white")
    print(f"written: {args.output}")


if __name__ == "__main__":
    main()
