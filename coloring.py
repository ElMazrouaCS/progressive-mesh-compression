"""Connectivity coding by face coloring.

Two schemes from the paper are available, chosen per level:

* 4 colors (2 bits per face): 0 outside patches, 1..3 for faces of a patch,
  two adjacent patches always having different colors.
* 2 colors (1 bit per face): each patch is triangulated as a zigzag strip; its
  middle triangles get 1 and its two end triangles get 0. The decoder recovers
  the end triangles from the shape of the strip of ones.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable, Sequence

import numpy as np

from mesh import Mesh, canonical_face

NUM_COLORS = 3


# ------------------------------------------------------------------ shared
def canonical_order(mesh: Mesh) -> list[int]:
    """Face ids sorted by canonical vertex triplet. Encoder and decoder get the
    same order because they share the same vertex numbering."""
    return sorted(mesh.faces, key=lambda fid: canonical_face(mesh.faces[fid]))


def _components(mesh: Mesh, order: list[int], label_of: dict[int, int], keep) -> list[list[int]]:
    """Edge-connected components of faces sharing a kept label, in discovery
    order (breadth-first search seeded in canonical order)."""
    visited: set[int] = set()
    comps = []
    for seed in order:
        c = label_of[seed]
        if not keep(c) or seed in visited:
            continue
        visited.add(seed)
        comp, queue = [], deque([seed])
        while queue:
            fid = queue.popleft()
            comp.append(fid)
            for u, w in Mesh.face_halfedges(mesh.faces[fid]):
                other = mesh.halfedges.get((w, u))
                if other is not None and other not in visited and label_of[other] == c:
                    visited.add(other)
                    queue.append(other)
        comps.append(comp)
    return comps


# ---------------------------------------------------------------- 4 colors
def choose_color(neighbor_colors: Iterable[int]) -> int | None:
    """Smallest color in 1..3 not used by a neighboring patch, or None."""
    used = set(neighbor_colors)
    for c in range(1, NUM_COLORS + 1):
        if c not in used:
            return c
    return None


def find_patches(mesh: Mesh, order: list[int], colors: np.ndarray) -> list[list[int]]:
    """4 colors: a patch is a set of edge-connected faces with the same non-zero color."""
    if len(order) != len(colors):
        raise ValueError(f"{len(colors)} colors for {len(order)} faces")
    label_of = dict(zip(order, (int(c) for c in colors)))
    return _components(mesh, order, label_of, lambda c: c != 0)


# ---------------------------------------------------------------- 2 colors
def _sq_length(pos, a: int, b: int) -> int:
    d = np.asarray(pos[a], dtype=np.int64) - np.asarray(pos[b], dtype=np.int64)
    return int(d @ d)


def strip_end_edges(middles: Sequence[tuple[int, int, int]], pos) -> list[frozenset] | None:
    """Undirected edges through which the two end triangles attach to the strip
    of middle triangles. Returns None if the shape is ambiguous.

    Rules (shared by encoder and decoder):

    * 1 middle triangle (pentagon): the ends touch its two edges other than the
      shortest one, which must be strictly the shortest;
    * 2 middle triangles (hexagon): the Z is never mirrored; each end attaches
      through the half-edge entering the vertex opposite the shared edge;
    * 3 or more: the diagonals of a zigzag alternate, which fixes the ends.
    """
    m = len(middles)
    if m == 1:
        a, b, c = middles[0]
        edges = [(a, b), (b, c), (c, a)]
        lengths = [_sq_length(pos, u, w) for u, w in edges]
        shortest = sorted(lengths)
        if shortest[0] == shortest[1]:
            return None
        i = lengths.index(shortest[0])
        return [frozenset(e) for j, e in enumerate(edges) if j != i]

    # adjacency graph of the middle triangles
    owners = defaultdict(list)
    for t, f in enumerate(middles):
        for e in Mesh.face_halfedges(f):
            owners[frozenset(e)].append(t)
    links = defaultdict(list)                       # triangle -> [(neighbor, shared edge)]
    for e, ts in owners.items():
        if len(ts) == 2:
            links[ts[0]].append((ts[1], e))
            links[ts[1]].append((ts[0], e))
    ends = [t for t in range(m) if len(links[t]) == 1]
    if len(ends) != 2 or any(len(links[t]) > 2 for t in range(m)):
        return None

    result = []
    for t in ends:
        nxt, shared = links[t][0]
        apex = (set(middles[t]) - shared).pop()    # vertex opposite the shared edge
        if m == 2:
            entering = [(u, w) for u, w in Mesh.face_halfedges(middles[t]) if w == apex][0]
            result.append(frozenset(entering))
        else:
            following = [e for k, e in links[nxt] if k != t][0]
            common = shared & following
            if len(common) != 1:
                return None
            other = next(iter(shared - common))
            result.append(frozenset((apex, other)))
    return result


def find_patches_2(mesh: Mesh, order: list[int], bits: np.ndarray, pos) -> list[list[int]]:
    """2 colors: each strip of faces labelled 1, plus its two end faces, is a patch."""
    if len(order) != len(bits):
        raise ValueError(f"{len(bits)} bits for {len(order)} faces")
    label_of = dict(zip(order, (int(b) for b in bits)))
    patches, used = [], set()
    for comp in _components(mesh, order, label_of, lambda b: b == 1):
        inside = set(comp)
        ends = strip_end_edges([mesh.faces[f] for f in comp], pos)
        if ends is None:
            raise ValueError("ambiguous triangle strip")
        end_faces = []
        for edge in ends:
            u, w = tuple(edge)
            # the half-edge belongs to a strip face; the end triangle is on the other side
            inner = (u, w) if mesh.halfedges.get((u, w)) in inside else (w, u)
            end = mesh.halfedges.get((inner[1], inner[0]))
            if end is None or end in inside or end in used or label_of[end] != 0:
                raise ValueError("end triangle not found")
            end_faces.append(end)
        used.update(end_faces)
        patches.append([end_faces[0], *comp, end_faces[1]])
    return patches


def find_level_patches(mesh: Mesh, order: list[int], labels: np.ndarray, scheme: int, pos) -> list[list[int]]:
    """Find the patches of one level according to its scheme (4 or 2 colors)."""
    if scheme == 4:
        return find_patches(mesh, order, labels)
    return find_patches_2(mesh, order, labels, pos)


# --------------------------------------------------------------- bit packing
def pack_labels(labels: np.ndarray, scheme: int) -> bytes:
    """4 colors: 2 bits per face (4 faces per byte); 2 colors: 1 bit per face."""
    c = np.asarray(labels, dtype=np.uint8)
    if scheme == 2:
        return np.packbits(c).tobytes()
    c = np.concatenate([c, np.zeros((-len(c)) % 4, dtype=np.uint8)]).reshape(-1, 4)
    return (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).astype(np.uint8).tobytes()


def unpack_labels(data: bytes, count: int, scheme: int) -> np.ndarray:
    """Inverse of :func:`pack_labels`; ``count`` is the number of faces."""
    b = np.frombuffer(data, dtype=np.uint8)
    if scheme == 2:
        return np.unpackbits(b, count=count).astype(np.uint8)
    c = np.stack([b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3], axis=1).reshape(-1)
    return c[:count].astype(np.uint8)
