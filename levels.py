"""Multiresolution hierarchy: decimation (fine to coarse), then serialization
of the refinement levels in transmission order (coarse to fine).

Vertices are renumbered in transmission order: first those of the base mesh,
then the reinserted vertices in the order the decoder rebuilds them. Encoder
and decoder therefore share the same numbering, which defines the canonical
order in which labels are read.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from coloring import canonical_order, find_level_patches
from decimation import DecimationParams, Removal, decimate_level
from io_utils import Quantizer
from mesh import Mesh, canonical_face
from predict import residual

COLORINGS = ("4", "2", "auto")


@dataclass
class Level:
    scheme: int               # 4 or 2 colors
    labels: np.ndarray        # one label per face of the coarser mesh, canonical order
    residuals: np.ndarray     # (k, 3) integers, one per patch, discovery order


@dataclass
class ProgressiveMesh:
    quantizer: Quantizer
    base_positions: np.ndarray            # (n0, 3) quantized positions of M0
    base_faces: np.ndarray                # (m0, 3) faces of M0, canonical order
    levels: list[Level]                   # coarsest first
    num_vertices: int                     # total number of vertices at the end
    fixed_faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    # faces that cannot be inserted in the structure (non-manifold, badly oriented):
    # sent as-is with M0; their vertices are never removed
    vertex_order: np.ndarray | None = field(default=None, compare=False)  # new id -> original id (encoder only)


@dataclass(frozen=True)
class HierarchyParams:
    decimation: DecimationParams = DecimationParams()
    coloring: str = "4"                   # "4", "2" or "auto" (chosen per level)
    min_vertices: int = 16
    max_levels: int = 64
    min_removed_fraction: float = 0.01


def insert_vertex(mesh: Mesh, patch: list[int], cycle: list[int], v: int) -> list[tuple[int, tuple[int, int, int], bool]]:
    """Replace a patch by the fan of triangles around the new vertex ``v``.

    The d-2 face ids of the patch are reused; two new face ids are created.
    Returns ``(face id, face, is_new)`` for every face of the fan.
    """
    for fid in patch:
        mesh.remove_face(fid)
    d = len(cycle)
    events = []
    for j in range(d):
        face = (v, cycle[j], cycle[(j + 1) % d])
        if j < len(patch):
            events.append((mesh.add_face(*face, fid=patch[j]), face, False))
        else:
            events.append((mesh.add_face(*face), face, True))
    return events


def connectivity_cost(scheme: int, faces_after: int, removed: int) -> float:
    """Raw label bits per removed vertex for one level."""
    return (2 if scheme == 4 else 1) * faces_after / removed if removed else float("inf")


def _decimate(mesh: Mesh, pos: np.ndarray, params: HierarchyParams,
              locked: frozenset[int]) -> tuple[Mesh, int, list[Removal]]:
    """One level, with the requested scheme or, in auto mode, the cheaper of the two."""
    if params.coloring != "auto":
        scheme = int(params.coloring)
        return mesh, scheme, decimate_level(mesh, pos, params.decimation, scheme, locked=locked)
    best = None
    for scheme in (2, 4):
        trial = mesh.copy()
        removals = decimate_level(trial, pos, params.decimation, scheme, locked=locked)
        cost = connectivity_cost(scheme, trial.num_faces, len(removals))
        if best is None or cost < best[0]:
            best = (cost, trial, scheme, removals)
    return best[1], best[2], best[3]


def build_hierarchy(mesh: Mesh, pos: np.ndarray, params: HierarchyParams = HierarchyParams(),
                    locked: frozenset[int] = frozenset()) -> tuple[Mesh, list[tuple[int, list[Removal]]]]:
    """Decimate down to the base mesh.

    Returns ``(M0, [(scheme, removals)])`` with levels ordered finest first.
    """
    if params.coloring not in COLORINGS:
        raise ValueError(f"unknown coloring: {params.coloring}")
    records: list[tuple[int, list[Removal]]] = []
    while len(records) < params.max_levels and mesh.num_vertices > params.min_vertices:
        n = mesh.num_vertices
        mesh, scheme, removals = _decimate(mesh, pos, params, locked)
        if not removals:
            break
        records.append((scheme, removals))
        if len(removals) < params.min_removed_fraction * n:
            break
    return mesh, records


def serialize(base: Mesh, records: list[tuple[int, list[Removal]]], q: np.ndarray, quantizer: Quantizer,
              fixed: list[tuple[int, int, int]] = ()) -> ProgressiveMesh:
    """Replay the levels from coarsest to finest, exactly like the decoder, to
    produce labels and residuals in the order the decoder will read them."""
    # vertices of the faces set aside belong to the base mesh
    base_order = sorted(set(base.vertices()) | {v for f in fixed for v in f})
    order = list(base_order)
    new_id = {v: i for i, v in enumerate(order)}
    base_faces = sorted(canonical_face(tuple(new_id[x] for x in f)) for f in base.faces.values())
    current = Mesh.from_faces(base_faces)
    positions = [q[v] for v in order]

    levels = []
    for scheme, removals in reversed(records):
        owner, label_of = {}, {}
        for idx, r in enumerate(removals):
            for f, lab in zip(r.patch, r.labels):
                key = canonical_face(tuple(new_id[x] for x in f))
                owner[key], label_of[key] = idx, lab

        face_order = canonical_order(current)
        labels = np.array([label_of.get(canonical_face(current.faces[fid]), 0) for fid in face_order], dtype=np.uint8)
        patches = find_level_patches(current, face_order, labels, scheme, positions)
        if len(patches) != len(removals):
            raise RuntimeError("recovered patches do not match the removals")

        res = np.zeros((len(patches), 3), dtype=np.int64)
        for i, patch in enumerate(patches):
            keys = {canonical_face(current.faces[fid]) for fid in patch}
            r = removals[owner[next(iter(keys))]]
            if keys != {canonical_face(tuple(new_id[x] for x in f)) for f in r.patch}:
                raise RuntimeError("recovered patch is incomplete")
            cycle = current.boundary_cycle(patch)
            v = len(order)
            new_id[r.vertex] = v
            order.append(r.vertex)
            res[i] = residual(q[r.vertex], np.array([positions[w] for w in cycle]))
            positions.append(q[r.vertex])
            insert_vertex(current, patch, cycle, v)
        levels.append(Level(scheme, labels, res))

    return ProgressiveMesh(
        quantizer=quantizer,
        base_positions=q[base_order].astype(np.int64).reshape(-1, 3),
        base_faces=np.array(base_faces, dtype=np.int64).reshape(-1, 3),
        levels=levels,
        num_vertices=len(order),
        fixed_faces=np.array([[new_id[v] for v in f] for f in fixed], dtype=np.int64).reshape(-1, 3),
        vertex_order=np.array(order, dtype=np.int64),
    )


def encode(vertices: np.ndarray, faces: np.ndarray, bits: int = 12,
           params: HierarchyParams = HierarchyParams()) -> ProgressiveMesh:
    """Full encoder: quantization, decimation hierarchy, serialization."""
    quantizer = Quantizer.fit(vertices, bits)
    q = quantizer.quantize(vertices)
    mesh, fixed = Mesh.from_faces_tolerant(faces)
    locked = frozenset(v for f in fixed for v in f)
    base, records = build_hierarchy(mesh, q, params, locked)
    return serialize(base, records, q, quantizer, fixed)
