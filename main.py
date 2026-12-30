"""Progressive compression of a triangle mesh (Cohen-Or, Levin & Remez, 1999).

    python main.py models/fandisk.obj                      # 4-coloring (default)
    python main.py models/fandisk.obj --coloring auto      # 2 or 4 colors, chosen per level
    python main.py models/fandisk.obj --compare naive=out/fandisk_naive.obja
    python main.py models/fandisk.obj --color-levels --export-levels out/levels

The OBJA file contains an ``s`` line (cumulative size in bytes) after M0 and
after each level. By default it declares the size of the compressed .pmc
stream, i.e. the actual bit rate.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import Counter

import numpy as np

import bitstream
from decimation import DecimationParams
from decoder import Decoder
from evaluate import Reference, obja_curve, plot_curves, stream_curve, write_csv
from io_utils import read_obj, write_obj
from levels import COLORINGS, HierarchyParams, encode
from mesh import canonical_face
from obja_writer import replay_obja, write_obja


def check_lossless(pm, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Fully decode and compare with the quantized input (positions and connectivity)."""
    pos, out_faces = Decoder(pm).run().current()
    order = pm.vertex_order
    if not np.array_equal(pos, pm.quantizer.quantize(vertices)[order]):
        raise AssertionError("decoded positions differ from the quantized input")
    got = {canonical_face(tuple(int(order[x]) for x in f)) for f in out_faces}
    expected = {canonical_face(tuple(int(x) for x in f)) for f in faces}
    if got != expected:
        raise AssertionError("decoded connectivity differs from the input")


def check_obja(path: str, pm) -> None:
    """Replay the written OBJA file and check that it yields the decoded mesh."""
    *_, (_, vertices, faces) = replay_obja(path)
    pos, ref_faces = Decoder(pm).run().current()
    ok = (len(vertices) == len(pos) and np.allclose(vertices, pm.quantizer.dequantize(pos), atol=pm.quantizer.step)
          and {canonical_face(tuple(t)) for t in faces.tolist()} == {canonical_face(tuple(t)) for t in ref_faces.tolist()})
    if not ok:
        raise AssertionError("replaying the OBJA file does not yield the decoded mesh")


def export_levels(directory: str, name: str, pm) -> None:
    """Write one OBJ per level (M0, M1, ...) to inspect them in any viewer."""
    os.makedirs(directory, exist_ok=True)
    decoder = Decoder(pm)
    while True:
        pos, faces = decoder.current()
        write_obj(os.path.join(directory, f"{name}_level{decoder.level:02d}.obj"), pm.quantizer.dequantize(pos), faces)
        if decoder.done:
            break
        decoder.step()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="input .obj file")
    parser.add_argument("-o", "--outdir", default="out", help="output directory (default: out)")
    parser.add_argument("--coloring", choices=COLORINGS, default="4",
                        help="coloring scheme: 4 colors, 2 colors, or chosen per level (auto)")
    parser.add_argument("--bits", type=int, default=12, help="quantization bits per coordinate (<= 16)")
    parser.add_argument("--max-valence", type=int, default=12, help="largest valence of a removable vertex")
    parser.add_argument("--min-cos", type=float, default=0.2,
                        help="minimum cosine between a new triangle and the vertex normal (anti-flip guard)")
    parser.add_argument("--min-vertices", type=int, default=16, help="target size of the base mesh")
    parser.add_argument("--declared-size", choices=("pmc", "none"), default="pmc",
                        help="size declared by the OBJA 's' lines: compressed stream size (pmc) or none")
    parser.add_argument("--color-levels", action="store_true",
                        help="color the faces of each level in the OBJA file ('fc' lines)")
    parser.add_argument("--export-levels", metavar="DIR", help="write one OBJ per level into DIR")
    parser.add_argument("--no-eval", action="store_true", help="skip the rate/distortion curves")
    parser.add_argument("--compare", action="append", default=[], metavar="NAME=FILE.obja",
                        help="add another OBJA file to the curves (repeatable)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.input))[0]
    out = lambda ext: os.path.join(args.outdir, name + ext)

    vertices, faces = read_obj(args.input)
    print(f"{name}: {len(vertices)} vertices, {len(faces)} faces, coloring {args.coloring}")

    # --- encode ------------------------------------------------------------
    t0 = time.perf_counter()
    params = HierarchyParams(DecimationParams(args.max_valence, args.min_cos), args.coloring,
                             min_vertices=args.min_vertices)
    pm = encode(vertices, faces, args.bits, params)
    t_enc = time.perf_counter() - t0

    data, stats = bitstream.encode(pm)
    with open(out(".pmc"), "wb") as f:
        f.write(data)

    # --- lossless check: read the written stream back, decode and compare ---
    t0 = time.perf_counter()
    decoded = bitstream.decode(data)
    Decoder(decoded).run()
    t_dec = time.perf_counter() - t0
    decoded.vertex_order = pm.vertex_order
    check_lossless(decoded, vertices, faces)

    # --- OBJA output ---------------------------------------------------------
    sizes = [bits // 8 for bits in stats.cumulative_bits()] if args.declared_size == "pmc" else None
    write_obja(out(".obja"), pm, sizes, args.color_levels)
    check_obja(out(".obja"), pm)
    if args.export_levels:
        export_levels(args.export_levels, name, pm)

    # --- report ------------------------------------------------------------
    n = len(vertices)
    conn, geom = sum(stats.connectivity_bytes), sum(stats.geometry_bytes)
    schemes = Counter(level.scheme for level in pm.levels)
    print(f"levels: {len(pm.levels)} ({schemes[4]} with 4 colors, {schemes[2]} with 2 colors)   "
          f"base mesh: {len(pm.base_positions)} vertices, {len(pm.base_faces)} faces")
    print(f"encode {t_enc:.2f} s   decode {t_dec:.2f} s   lossless: OK   OBJA replay: OK")
    print(f"stream {stats.total_bytes} B = {8 * stats.total_bytes / n:.2f} bits/vertex "
          f"(connectivity {8 * conn / n:.2f}, geometry {8 * geom / n:.2f}, "
          f"header + base {8 * (stats.header_bytes + stats.base_bytes) / n:.2f})")
    print(f"obja   {os.path.getsize(out('.obja'))} B   obj {os.path.getsize(args.input)} B")

    if args.no_eval:
        return

    # --- rate/distortion curves ----------------------------------------------
    ref = Reference(vertices, faces)
    curves = {"compressed stream (.pmc)": stream_curve(pm, stats, ref)}
    if args.declared_size == "none":
        curves[".obja file"] = obja_curve(out(".obja"), ref, n)
    for spec in args.compare:
        label, path = spec.split("=", 1)
        curves[label] = obja_curve(path, ref, n)
    for i, rows in enumerate(curves.values()):
        write_csv(out(f"_rd_{i}.csv"), rows)
    plot_curves(out("_rd.png"), curves, title=f"{name} (coloring: {args.coloring})")
    print(f"rate/distortion plot: {out('_rd.png')}")


if __name__ == "__main__":
    main()
