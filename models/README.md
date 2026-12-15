# Models

## `models/test/` — small generated meshes (`tools/make_test_meshes.py`)

| File | Vertices | Purpose |
|---|---|---|
| tetrahedron.obj | 4 | minimal unit tests (valence 3) |
| octahedron.obj | 6 | valence 4 everywhere (2-coloring cannot remove anything) |
| icosahedron.obj | 12 | valence 5 everywhere |
| icosphere1/2/3.obj | 42 / 162 / 642 | regular spheres, first multi-level runs |
| torus.obj | 288 | closed, genus 1, valence 6 everywhere |
| grid8.obj | 64 | open surface (boundary vertices are kept) |

## `models/` — real, closed and clean meshes

| File | Vertices | Notes |
|---|---|---|
| fandisk.obj | 6 475 | mechanical part with sharp creases |
| armadillo.obj | 49 990 | large model for the final curves |
| stanford-bunny.obj | 35 947 | 223 boundary edges (holes), 1 113 unused vertices |

## `models/edge_cases/` — robustness tests

| File | Issue |
|---|---|
| cow.obj | 1 non-manifold vertex (two fans touching at one point) |
| teapot.obj | 1 036 boundary edges, 38 non-manifold vertices |

Real models come from [alecjacobson/common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models)
(see that repository for their original sources and terms).

Diagnose any mesh with `python tools/check_mesh.py path/to/mesh.obj`.
