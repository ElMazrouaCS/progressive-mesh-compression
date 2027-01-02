<div align="center">

# Progressive Mesh Compression

A progressive 3D mesh codec written from scratch in Python: the model arrives coarse first and gets
sharper with every packet, like a progressive JPEG for triangle meshes.

[![tests](https://github.com/ElMazrouaCS/progressive-mesh-compression/actions/workflows/tests.yml/badge.svg)](https://github.com/ElMazrouaCS/progressive-mesh-compression/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/tests-67%20passing-2ea44f)

<img src="docs/images/armadillo.gif" width="460" alt="Armadillo decoded progressively, from 14 to 49,990 vertices">

<i>Decoding the 50k-vertex Armadillo. The shape is clear after 15 KB, 10% of the stream.</i>

</div>

## Overview

Sending a 3D model usually means waiting for the whole file before anything can be drawn. This
project implements the progressive compression scheme of Cohen-Or, Levin and Remez (1999): the
encoder simplifies the mesh level by level down to a few vertices, and the decoder rebuilds it in
reverse. Every prefix of the stream is a valid mesh that can be rendered.

| | |
|---|---|
| Compression | Armadillo: 4.5 MB OBJ -> 157 KB (29x smaller than OBJ, 10x smaller than gzip) |
| Progressive | a recognizable model after 10% of the stream (RMS error 0.16% of the model size) |
| Exact | the decoded mesh matches the encoder's input vertex by vertex, checked on every run |
| Tested | 67 tests, CI on Linux and Windows |

What is implemented:

- Mesh decimation by independent vertex sets, with hole retriangulation under topological and
  geometric checks (no flipped triangles, no duplicate edges, no valence below 3).
- Connectivity coding with face labels: the decoder finds every hole from a 2-bit (or 1-bit) label
  per face, so no vertex index or neighbor list is transmitted.
- Geometry prediction in integer arithmetic, so the encoder and the decoder never drift apart.
- A custom binary format: canonical Huffman coding, variable-length integers, bit packing, zlib.
- Support for real-world meshes with holes, non-manifold vertices and non-manifold edges.
- Evaluation tools: exact point-to-triangle distances, rate/distortion curves, benchmarks, and an
  OpenGL viewer.

## Results

<img src="docs/images/size_comparison.png" width="720" alt="File size comparison on the Armadillo model">

<img src="docs/images/rd_curves.png" width="720" alt="Error as a function of the share of the stream received">

| Model | Vertices | Compressed | Bits per vertex | Encode | Decode |
|---|---:|---:|---:|---:|---:|
| Fandisk | 6,475 | 28 KB | 35.7 | 1.7 s | 0.3 s |
| Stanford Bunny | 34,834 | 115 KB | 27.1 | 12.6 s | 2.6 s |
| Armadillo | 49,990 | 157 KB | 25.7 | 17.4 s | 3.6 s |

Coordinates are quantized to 12 bits per axis (final error: 0.003% of the model size). Apart from
this quantization the codec is lossless. The OBJ, gzip and xz sizes refer to the original text file.

## How it works

<img src="docs/images/patches.png" width="820" alt="Patches colored by their label, then replaced by fans of triangles">

```mermaid
flowchart LR
    A[OBJ file] --> B[Quantize<br/>12 bits]
    B --> C[Half-edge mesh]
    C --> D{Decimate one level}
    D -->|repeat| D
    D --> E[Base mesh<br/>about 16 vertices]
    E --> F[Serialize levels<br/>coarse to fine]
    F --> G[.pmc stream<br/>Huffman + zlib]
    F --> H[.obja file<br/>web viewer]
    G --> I[Decoder]
    I --> J[Lossless check]
```

1. **Simplify.** Each level removes an independent set of vertices (no two of them are neighbors),
   about a third of the mesh. Each hole is filled with a few triangles called a patch.
2. **Label.** Every face gets a label so that one color is one patch, and two neighboring patches
   never share a color (left image). This costs about 2 bits per face before compression.
3. **Predict.** Each removed vertex is predicted as the barycenter of its patch boundary, computed
   with integers. Only the residual is stored, then Huffman coded.
4. **Decode.** The decoder finds the patches from the labels, rebuilds each vertex from its prediction
   and residual, and replaces each patch with a fan of triangles around it (right image). This repeats
   until the full model is back.

## Quick start

```bash
git clone https://github.com/ElMazrouaCS/progressive-mesh-compression.git
cd progressive-mesh-compression
pip install -r requirements.txt

python main.py models/armadillo.obj --no-eval     # encode, decode, verify
python tools/view_pmc.py out/armadillo.pmc        # step through the levels with the arrow keys
```

```
armadillo: 49990 vertices, 99976 faces, coloring 4
levels: 28 (28 with 4 colors, 0 with 2 colors)   base mesh: 14 vertices, 24 faces
encode 17.37 s   decode 3.58 s   lossless: OK   OBJA replay: OK
stream 160707 B = 25.72 bits/vertex (connectivity 10.79, geometry 14.89, header + base 0.04)
```

<details>
<summary><b>More examples</b></summary>

```bash
# rate/distortion curves, written to out/fandisk_rd.png
python main.py models/fandisk.obj

# mix 1-bit and 2-bit labels, chosen per level for the lowest cost
python main.py models/fandisk.obj --coloring auto

# a mesh with holes and non-manifold vertices
python tools/check_mesh.py models/edge_cases/teapot.obj
python main.py models/edge_cases/teapot.obj --no-eval

# one OBJ per level, to open in any 3D viewer
python main.py models/fandisk.obj --export-levels out/levels

# regenerate the figures of this README
python tools/make_demo_gif.py out/armadillo.pmc -o docs/images/armadillo.gif --name "Armadillo, 50k vertices"
python tools/render_patches.py models/fandisk.obj -o docs/images/patches.png

# compare coding schemes and benchmark several models
python tools/compare_schemes.py models/fandisk.obj models/stanford-bunny.obj
python tools/benchmark.py models/*.obj -o out/benchmark
```

Stepping through the decoder in Python:

```python
from io_utils import read_obj
from levels import encode
from decoder import Decoder

pm = encode(*read_obj("models/test/icosphere3.obj"))
dec = Decoder(pm)
while not dec.done:
    added = dec.step()
    print(f"level {dec.level}: +{len(added)} vertices -> {dec.count}, {len(dec.mesh.faces)} faces")
```

Viewer controls (`tools/view_pmc.py`): left/right arrows change level, Home/End jump to the first or
last level, C highlights the new faces, W toggles the wireframe, and the mouse rotates, pans and zooms.

</details>

## Implementation notes

- **Half-edges in a dictionary.** The mesh is stored as `(a, b) -> face`, and the twin of `(a, b)` is
  `(b, a)`. Editing a face changes three keys, with no pointers to rewire, and inserting a half-edge
  that already exists raises an error right away.
- **The encoder replays the decoder.** Serialization runs the decoder's own logic to produce the stream
  and checks that each patch it finds matches the vertex that was removed, so both sides always agree.
- **Deterministic ordering.** Vertices are renumbered in transmission order, and faces are read in a
  canonical order that both sides compute independently. The number of labels per level is not even
  stored, since the decoder can derive it.
- **Removal order.** Flat, well-predicted vertices are removed first, and sharp features stay in the
  coarse levels, which gives better early previews for fewer bits.
- **Exact error metric.** Distortion uses exact point-to-triangle distances on candidates from a k-d
  tree. A point-cloud metric would report an error floor about 100 times too high.
- **Tests.** Round trips for every scheme and shape, Euler characteristic checks at every level,
  Huffman and bit-packing round trips, OBJA replay, plus lint and an end-to-end run in CI.

<details>
<summary><b>Command-line options</b></summary>

| Option | Default | Description |
|---|---|---|
| `-o, --outdir DIR` | `out` | output directory |
| `--coloring {4,2,auto}` | `4` | 2-bit labels, 1-bit labels, or the cheaper one per level |
| `--bits N` | `12` | quantization bits per coordinate (1 to 16) |
| `--max-valence N` | `12` | largest valence of a removable vertex |
| `--min-cos X` | `0.2` | minimum orientation of new triangles (prevents flips) |
| `--min-vertices N` | `16` | target size of the base mesh |
| `--declared-size {pmc,none}` | `pmc` | cumulative size written on OBJA `s` lines |
| `--color-levels` | off | color the faces of each level in the OBJA file |
| `--export-levels DIR` | off | write one OBJ per level |
| `--no-eval` | off | skip the rate/distortion curves |
| `--compare NAME=FILE.obja` | | add another OBJA stream to the curves |

</details>

<details>
<summary><b>Stream format (.pmc)</b></summary>

```
"PMC3" | quantizer (33 bytes) | num_vertices, n0, m0, num_levels
block: base positions   (uint16, zlib)
block: base faces       (uint32, zlib)
block: faces set aside  (uint32, zlib; empty for a manifold mesh)
per level:
  block: scheme byte + packed labels (zlib)
  block: residuals (canonical Huffman)
```

Each block is a 4-byte length followed by its payload. The `.obja` output, an OBJ extended with
`ef`, `fc` and `s` lines, can be played in the [OBJA web viewer](https://git.tforgione.fr/tforgione/obja).

</details>

<details>
<summary><b>Project structure</b></summary>

```
main.py          command line: encode, verify, write .pmc/.obja, plot curves
mesh.py          half-edge mesh
io_utils.py      OBJ input/output, quantization
predict.py       integer barycentric prediction
coloring.py      canonical order, 4- and 2-coloring, patch recovery
decimation.py    one level: independent set, retriangulation, labels
levels.py        hierarchy and serialization
decoder.py       progressive decoder
bitstream.py     binary format, canonical Huffman
obja_writer.py   OBJA output and replay
evaluate.py      distances, rate/distortion curves
tools/           viewer, figure rendering, benchmarks, mesh diagnostics
tests/           pytest suite
models/          test shapes, real models, edge cases
```

</details>

## Next steps

- [ ] Better prediction near sharp creases (Fandisk spends 24 bits per vertex on geometry)
- [ ] Decimate boundary vertices as well, for a smaller base mesh on open models
- [ ] Speed up the main loops with Numba (about 3,000 vertices per second today)
- [ ] A WebGL viewer that streams the `.pmc` file directly in the browser

## References

- D. Cohen-Or, D. Levin, O. Remez. *Progressive Compression of Arbitrary Triangular Meshes.* IEEE Visualization 1999.
- H. Hoppe. *Progressive Meshes.* SIGGRAPH 1996.
- C. Ericson. *Real-Time Collision Detection*, section 5.1.5.
- Test models: [alecjacobson/common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models).