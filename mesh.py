"""Half-edge triangle mesh.

Half-edges are stored implicitly as oriented edges in a dictionary:
``(a, b) -> id of the face that contains the half-edge a->b``.
The twin of ``(a, b)`` is ``(b, a)``; the next half-edge is read from the
cyclic order of the face. A topological change therefore only inserts or
deletes three keys per face, with no pointers to rewire.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Iterator


class TopologyError(ValueError):
    """Raised when an operation would break the oriented manifold structure."""


class Mesh:
    def __init__(self) -> None:
        self.faces: dict[int, tuple[int, int, int]] = {}          # face id -> (a, b, c)
        self.halfedges: dict[tuple[int, int], int] = {}           # (a, b) -> face id
        self._out: defaultdict[int, set[int]] = defaultdict(set)  # v -> {w : v->w exists}
        self._in: defaultdict[int, set[int]] = defaultdict(set)   # v -> {u : u->v exists}
        self._next_fid = 0                                         # next free face id

    @classmethod
    def from_faces(cls, faces: Iterable[Iterable[int]]) -> "Mesh":
        mesh = cls()
        for a, b, c in faces:
            mesh.add_face(int(a), int(b), int(c))
        return mesh

    @classmethod
    def from_faces_tolerant(cls, faces: Iterable[Iterable[int]]) -> tuple["Mesh", list[tuple[int, int, int]]]:
        """Like :meth:`from_faces`, but faces that would break the manifold
        (edge shared by more than two faces, inconsistent orientation) are set
        aside instead of raising. Returns ``(mesh, rejected_faces)``."""
        mesh, rejected = cls(), []
        for a, b, c in faces:
            try:
                mesh.add_face(int(a), int(b), int(c))
            except TopologyError:
                rejected.append((int(a), int(b), int(c)))
        return mesh, rejected

    # ------------------------------------------------------------------ faces
    def add_face(self, a: int, b: int, c: int, fid: int | None = None) -> int:
        """Add the oriented face (a, b, c), optionally under a given face id."""
        if a == b or b == c or c == a:
            raise TopologyError(f"degenerate face {(a, b, c)}")
        hes = ((a, b), (b, c), (c, a))
        for he in hes:
            # an already used half-edge means a non-manifold edge or a flipped face
            if he in self.halfedges:
                raise TopologyError(f"half-edge {he} already in use")
        if fid is None:
            fid = self._next_fid
        elif fid in self.faces:
            raise TopologyError(f"face id {fid} already in use")
        self._next_fid = max(self._next_fid, fid + 1)
        self.faces[fid] = (a, b, c)
        for u, v in hes:
            self.halfedges[(u, v)] = fid
            self._out[u].add(v)
            self._in[v].add(u)
        return fid

    def remove_face(self, fid: int) -> tuple[int, int, int]:
        face = self.faces.pop(fid)
        a, b, c = face
        for u, v in ((a, b), (b, c), (c, a)):
            del self.halfedges[(u, v)]
            self._out[u].discard(v)
            self._in[v].discard(u)
        for x in face:
            if not self._out[x] and not self._in[x]:
                del self._out[x], self._in[x]
        return face

    @staticmethod
    def face_halfedges(face: tuple[int, int, int]) -> tuple[tuple[int, int], ...]:
        a, b, c = face
        return (a, b), (b, c), (c, a)

    # ---------------------------------------------------------------- queries
    def vertices(self) -> Iterator[int]:
        return iter(self._out.keys() | self._in.keys())

    @property
    def num_vertices(self) -> int:
        return len(self._out.keys() | self._in.keys())

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    def neighbors(self, v: int) -> set[int]:
        return self._out.get(v, set()) | self._in.get(v, set())

    def valence(self, v: int) -> int:
        return len(self.neighbors(v))

    def has_edge(self, a: int, b: int) -> bool:
        return (a, b) in self.halfedges or (b, a) in self.halfedges

    def faces_around(self, v: int) -> list[int]:
        """Fan of v: one face per outgoing half-edge."""
        return [self.halfedges[(v, w)] for w in self._out.get(v, ())]

    def is_boundary_vertex(self, v: int) -> bool:
        # interior vertex: every neighbor is both an outgoing and an incoming one
        return self._out.get(v, set()) != self._in.get(v, set())

    def ring(self, v: int) -> list[int] | None:
        """Neighbors of v in counter-clockwise order, or None if v lies on the
        boundary or is non-manifold (several fans touching at v)."""
        out = self._out.get(v)
        if not out or self.is_boundary_vertex(v):
            return None
        start = min(out)
        ring = [start]
        w = start
        for _ in range(len(out)):
            a, b, c = self.faces[self.halfedges[(v, w)]]
            w = a + b + c - v - w          # third vertex of the face (v, w, x)
            if w == start:
                break
            ring.append(w)
        else:
            return None
        return ring if len(ring) == len(out) else None

    def boundary_cycle(self, fids: Iterable[int]) -> list[int]:
        """Oriented boundary of a set of faces forming a topological disk."""
        fids = list(fids)
        inside = set(fids)
        succ: dict[int, int] = {}
        for fid in fids:
            for u, w in self.face_halfedges(self.faces[fid]):
                # boundary half-edge: its twin is outside the patch (or missing)
                if self.halfedges.get((w, u)) not in inside:
                    if u in succ:
                        raise TopologyError("patch boundary is not a simple loop")
                    succ[u] = w
        start = self.faces[fids[0]][0]
        if start not in succ:
            start = next(iter(succ))
        cycle = [start]
        while (w := succ[cycle[-1]]) != start:
            cycle.append(w)
            if len(cycle) > len(succ):
                raise TopologyError("patch boundary is not a simple loop")
        if len(cycle) != len(succ):
            raise TopologyError("patch boundary has several loops")
        return cycle

    def face_array(self) -> list[tuple[int, int, int]]:
        return list(self.faces.values())

    def copy(self) -> "Mesh":
        other = Mesh()
        other.faces = dict(self.faces)
        other.halfedges = dict(self.halfedges)
        other._out = defaultdict(set, {k: set(s) for k, s in self._out.items()})
        other._in = defaultdict(set, {k: set(s) for k, s in self._in.items()})
        other._next_fid = self._next_fid
        return other


def canonical_face(face: tuple[int, int, int]) -> tuple[int, int, int]:
    """Rotate the face so that its smallest vertex comes first (orientation kept)."""
    a, b, c = face
    if a < b and a < c:
        return a, b, c
    if b < c:
        return b, c, a
    return c, a, b
