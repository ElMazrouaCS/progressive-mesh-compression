"""Benchmark the program on a set of models: sizes, timings and distortion at
several bit rates, for the 4-color and auto schemes. Produces a Markdown table
and one figure per model.

    python tools/benchmark.py models/*.obj -o out/benchmark
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bitstream  # noqa: E402
from evaluate import Reference, plot_curves, stream_curve  # noqa: E402
from io_utils import read_obj  # noqa: E402
from levels import HierarchyParams, encode  # noqa: E402


def at_fraction(rows: list[dict], fraction: float, key: str) -> float:
    """Distortion at the first point whose rate reaches ``fraction`` of the total rate."""
    total = rows[-1]["bits"]
    return next(r[key] for r in rows if r["bits"] >= fraction * total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("-o", "--outdir", default="out/benchmark")
    parser.add_argument("--samples", type=int, default=15000)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    lines = ["| model | vertices | scheme | levels | M0 | connect. | geom. | total (b/v) | Hausdorff @10% | @25% | @50% | encode |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for path in args.models:
        name = os.path.splitext(os.path.basename(path))[0]
        vertices, faces = read_obj(path)
        n = len(vertices)
        ref = Reference(vertices, faces, samples=args.samples)
        curves = {}
        for coloring in ("4", "auto"):
            t0 = time.perf_counter()
            pm = encode(vertices, faces, params=HierarchyParams(coloring=coloring))
            dt = time.perf_counter() - t0
            _, s = bitstream.encode(pm)
            rows = stream_curve(pm, s, ref)
            curves[f"coloring {coloring}"] = rows
            h = [at_fraction(rows, f, "hausdorff") for f in (0.10, 0.25, 0.50)]
            lines.append(f"| {name} | {n} | {coloring} | {len(pm.levels)} | {len(pm.base_positions)} | "
                         f"{8 * sum(s.connectivity_bytes) / n:.2f} | {8 * sum(s.geometry_bytes) / n:.2f} | "
                         f"{8 * s.total_bytes / n:.2f} | {h[0]:.4f} | {h[1]:.4f} | {h[2]:.4f} | {dt:.1f} s |")
            print(lines[-1], flush=True)
        plot_curves(os.path.join(args.outdir, f"{name}.png"), curves, title=name)
    table = "\n".join(lines)
    with open(os.path.join(args.outdir, "results.md"), "w") as f:
        f.write("Distortions relative to the bounding-box diagonal; "
                "rates in bits per vertex of the original model (.pmc stream).\n\n" + table + "\n")
    print(f"\ntable: {os.path.join(args.outdir, 'results.md')}")


if __name__ == "__main__":
    main()
