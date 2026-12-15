"""Diagnose an OBJ mesh: can our method use it as is?

Usage: python tools/check_mesh.py models/edge_cases/cow.obj [other.obj ...]
"""
import sys
from collections import Counter, defaultdict


def read_obj(path):
    """Read an OBJ file: return (vertices, faces). Normals/textures are ignored, polygons kept as is."""
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                verts.append(tuple(float(x) for x in parts[1:4]))
            elif parts[0] == "f":
                # "12/5/3" -> 12; OBJ indices are 1-based -> convert to 0-based
                faces.append(tuple(int(p.split("/")[0]) - 1 for p in parts[1:]))
    return verts, faces


def diagnose(path):
    verts, faces = read_obj(path)
    sizes = Counter(len(f) for f in faces)
    tris = [f for f in faces if len(f) == 3]

    # directed and undirected edges
    edge_faces = defaultdict(int)    # {a,b} -> number of faces
    directed = Counter()             # (a,b) -> number of occurrences
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces[frozenset((u, v))] += 1
            directed[(u, v)] += 1

    used = {v for f in tris for v in f}
    boundary = sum(1 for n in edge_faces.values() if n == 1)
    nonmanifold = sum(1 for n in edge_faces.values() if n > 2)
    bad_orient = sum(1 for n in directed.values() if n > 1)
    degenerate = sum(1 for f in tris if len(set(f)) < 3)

    # non-manifold vertices: the triangles around a vertex must form a single fan
    around = defaultdict(list)
    for t in tris:
        for v in t:
            around[v].append(t)
    pinched = 0
    for v, ts in around.items():
        # connected components of the triangles around v (linked if they share an edge through v)
        parent = list(range(len(ts)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        by_edge = defaultdict(list)
        for i, t in enumerate(ts):
            for w in t:
                if w != v:
                    by_edge[w].append(i)
        for idx in by_edge.values():
            for j in idx[1:]:
                parent[find(j)] = find(idx[0])
        if len({find(i) for i in range(len(ts))}) > 1:
            pinched += 1

    valence = Counter()
    for e in edge_faces:
        for v in e:
            valence[v] += 1
    V, E, F = len(used), len(edge_faces), len(tris)

    print(f"== {path}")
    print(f"  vertices: {len(verts)} (used: {V})   faces: {len(faces)}  sizes: {dict(sizes)}")
    print(f"  edges: {E}   Euler V-E+F = {V - E + F}")
    if valence:
        vals = list(valence.values())
        print(f"  valence: mean {sum(vals)/len(vals):.2f}, min {min(vals)}, max {max(vals)}")
    print(f"  boundary edges: {boundary}   non-manifold edges (>2 faces): {nonmanifold}")
    print(f"  inconsistent orientation: {bad_orient}   degenerate triangles: {degenerate}"
          f"   non-manifold vertices: {pinched}")
    clean = sizes.keys() <= {3} and nonmanifold == bad_orient == degenerate == pinched == 0
    if clean and boundary == 0:
        print("  => closed and clean: ideal to start with")
    elif clean:
        print("  => clean but with boundaries: good edge-case test")
    else:
        print("  => not fully clean: still supported (non-manifold parts are kept, never decimated)")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        diagnose(p)
