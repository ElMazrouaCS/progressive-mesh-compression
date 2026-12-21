"""One decimation level: independent set, vertex removal, hole
retriangulation and face labelling (4 or 2 colors)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from coloring import choose_color, strip_end_edges
from mesh import Mesh
from predict import residual


@dataclass(frozen=True)
class DecimationParams:
    max_valence: int = 12
    min_cos: float = 0.2      # minimum cosine between a patch triangle normal and the vertex normal


@dataclass
class Removal:
    vertex: int
    ring: list[int]                       # neighbors, counter-clockwise
    patch: list[tuple[int, int, int]]     # the d-2 faces that fill the hole
    labels: list[int]                     # label of each patch face (color or bit)


@dataclass(frozen=True)
class Layout:
    """One possible triangulation of the hole, expressed as positions in the ring."""
    tris: tuple[tuple[int, int, int], ...]
    chords: tuple[tuple[int, int], ...]        # interior edges created
    middles: tuple[int, ...]                   # 2 colors: indices of the triangles labelled 1
    middle_edges: tuple[tuple[int, int], ...]  # boundary edge of each triangle labelled 1


def _edge(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


@lru_cache(maxsize=None)
def _layouts(d: int, scheme: int) -> tuple[Layout, ...]:
    """The d candidate triangulations of a d-sided hole.

    4 colors: fans from each ring vertex k.
    2 colors: zigzags k, k+1, k-1, k+2, k-2, ...; triangles follow the cyclic
    order of the ring, hence the same orientation as the rest of the mesh.
    """
    layouts = []
    for k in range(d):
        if scheme == 4:
            tris = tuple((k, (k + j) % d, (k + j + 1) % d) for j in range(1, d - 1))
            chords = tuple((k, (k + j) % d) for j in range(2, d - 1))
            layouts.append(Layout(tris, chords, (), ()))
            continue
        seq = [k] + [(k + (t + 1) // 2) % d if t % 2 else (k - t // 2) % d for t in range(1, d)]
        tris = tuple(tuple(sorted(seq[i:i + 3], key=lambda x: (x - k) % d)) for i in range(d - 2))
        chords = tuple((seq[j], seq[j + 1]) for j in range(1, d - 2))
        middles = tuple(range(1, d - 3))
        middle_edges = tuple((seq[i], seq[i + 2]) for i in middles)
        layouts.append(Layout(tris, chords, middles, middle_edges))
    return tuple(layouts)


def _topology_ok(mesh: Mesh, ring: list[int], valence: list[int], layout: Layout) -> bool:
    """No chord may already exist, and every ring vertex keeps a valence >= 3."""
    if any(mesh.has_edge(ring[a], ring[b]) for a, b in layout.chords):
        return False
    gain = Counter()
    for a, b in layout.chords:
        gain[a] += 1
        gain[b] += 1
    return all(valence[i] - 1 + gain[i] >= 3 for i in range(len(ring)))


def _decodable(ring: list[int], pos: np.ndarray, layout: Layout) -> bool:
    """2 colors: the decoder must recover exactly the two end triangles."""
    middles = [tuple(ring[i] for i in layout.tris[t]) for t in layout.middles]
    ends = strip_end_edges(middles, pos)
    first, last = layout.chords[0], layout.chords[-1]
    expected = {frozenset((ring[first[0]], ring[first[1]])), frozenset((ring[last[0]], ring[last[1]]))}
    return ends is not None and set(ends) == expected


def _best_layout(mesh: Mesh, pos: np.ndarray, v: int, ring: list[int], scheme: int,
                 params: DecimationParams, ones_edges: set) -> Layout | None:
    """Best valid triangulation of the hole left by v, or None.

    Candidates are ranked by the worst cosine between their triangle normals and
    the vertex normal (a flipped or flat triangle has a low cosine).
    """
    d = len(ring)
    p = pos[ring].astype(np.float64)
    rel = p - pos[v]
    normal = np.cross(rel, np.roll(rel, -1, axis=0)).sum(axis=0)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        return None
    normal /= norm

    layouts = _layouts(d, scheme)
    idx = np.array([lay.tris for lay in layouts])            # (d, d-2, 3)
    a, b, c = p[idx[..., 0]], p[idx[..., 1]], p[idx[..., 2]]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=-1)
    cos = np.where(length > 1e-12, (n @ normal) / np.maximum(length, 1e-12), -1.0)
    score = cos.min(axis=1)

    valence = [mesh.valence(w) for w in ring]
    for k in sorted(range(d), key=lambda k: (-score[k], k)):
        if score[k] <= params.min_cos:
            break
        lay = layouts[k]
        if not _topology_ok(mesh, ring, valence, lay):
            continue
        if scheme == 2:
            # two triangles labelled 1 from different patches must never touch
            if any(_edge(ring[i], ring[j]) in ones_edges for i, j in lay.middle_edges):
                continue
            if not _decodable(ring, pos, lay):
                continue
        return lay
    return None


def decimate_level(mesh: Mesh, pos: np.ndarray, params: DecimationParams = DecimationParams(),
                   scheme: int = 4, stats: Counter | None = None,
                   locked: frozenset[int] = frozenset()) -> list[Removal]:
    """Remove a maximal independent set of vertices from ``mesh`` (in place).

    Candidates are processed by increasing prediction error: well-predicted
    vertices (flat areas) go first, vertices that carry the shape stay longer.
    With 2 colors only valences >= 5 can be coded. Vertices in ``locked``
    (those of faces set aside at load time) are never removed.

    ``stats`` (optional) counts why candidates were skipped.
    """
    stats = Counter() if stats is None else stats
    min_valence = 5 if scheme == 2 else 3
    candidates = []
    for v in mesh.vertices():
        if v in locked:
            stats["locked vertex"] += 1
            continue
        ring = mesh.ring(v)
        if ring is None:
            stats["boundary or non-manifold"] += 1
            continue
        if not min_valence <= len(ring) <= params.max_valence:
            stats["valence out of range"] += 1
            continue
        err = residual(pos[v], pos[ring])
        candidates.append((int(err @ err), len(ring), v, ring))
    candidates.sort()

    blocked: set[int] = set()
    edge_color: dict[tuple[int, int], int] = {}    # 4 colors: patch color of each boundary edge
    ones_edges: set[tuple[int, int]] = set()       # 2 colors: boundary edges next to a triangle labelled 1
    removals: list[Removal] = []
    for _, d, v, ring in candidates:
        if v in blocked:
            stats["neighbor already removed"] += 1
            continue
        ring_edges = [_edge(ring[j], ring[(j + 1) % d]) for j in range(d)]
        color = 1
        if scheme == 4:
            color = choose_color(edge_color[e] for e in ring_edges if e in edge_color)
            if color is None:
                stats["no free color"] += 1
                continue
        lay = _best_layout(mesh, pos, v, ring, scheme, params, ones_edges)
        if lay is None:
            stats["no valid retriangulation"] += 1
            continue

        for fid in mesh.faces_around(v):
            mesh.remove_face(fid)
        patch = [tuple(ring[i] for i in t) for t in lay.tris]
        for face in patch:
            mesh.add_face(*face)
        if scheme == 4:
            labels = [color] * len(patch)
            for e in ring_edges:
                edge_color[e] = color
        else:
            labels = [1 if t in lay.middles else 0 for t in range(len(patch))]
            ones_edges.update(_edge(ring[i], ring[j]) for i, j in lay.middle_edges)
        blocked.add(v)
        blocked.update(ring)
        removals.append(Removal(v, ring, patch, labels))
    return removals
