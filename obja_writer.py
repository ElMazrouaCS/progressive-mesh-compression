"""OBJA output: the base mesh, then one vertex reinsertion per patch, level by level.

The ``Output`` class of ``obja.py`` (OBJA reference repository) is used when it is available;
:class:`ObjaOutput` provides the same interface and the same numbering
(arbitrary ids mapped to 1-based indices in creation order).
"""
from __future__ import annotations

import math
from collections import namedtuple
from typing import IO, Iterator

import numpy as np

from decoder import Decoder
from levels import ProgressiveMesh

try:
    import obja as _obja
except ImportError:
    _obja = None

Face = namedtuple("Face", "a b c")


class ObjaOutput:
    """Minimal drop-in replacement for ``obja.Output``."""

    def __init__(self, stream: IO[str]) -> None:
        self.stream = stream
        self.vertex_mapping: dict[int, int] = {}   # our id -> creation rank
        self.face_mapping: dict[int, int] = {}

    def add_vertex(self, index: int, vertex) -> None:
        self.vertex_mapping[index] = len(self.vertex_mapping)
        print("v {} {} {}".format(*vertex), file=self.stream)

    def add_face(self, index: int, face: Face) -> None:
        self.face_mapping[index] = len(self.face_mapping)
        print("f {} {} {}".format(*self._vertices(face)), file=self.stream)

    def edit_face(self, index: int, face: Face) -> None:
        print("ef {} {} {} {}".format(self.face_mapping[index] + 1, *self._vertices(face)), file=self.stream)

    def delete_face(self, index: int) -> None:
        print("df {}".format(self.face_mapping[index] + 1), file=self.stream)

    def _vertices(self, face: Face) -> tuple[int, int, int]:
        m = self.vertex_mapping
        return m[face.a] + 1, m[face.b] + 1, m[face.c] + 1


def make_output(stream: IO[str]):
    """The reference ``obja.Output`` if available, otherwise our equivalent."""
    if _obja is not None and all(hasattr(getattr(_obja, "Output", None), m) for m in ("add_vertex", "add_face", "edit_face")):
        return _obja.Output(stream)
    return ObjaOutput(stream)


LEVEL_COLORS = [(0.85, 0.85, 0.85), (0.95, 0.75, 0.1), (0.9, 0.45, 0.65), (0.15, 0.65, 0.7),
                (0.45, 0.7, 0.25), (0.55, 0.45, 0.85), (0.95, 0.55, 0.3)]


def write_obja(path: str, pm: ProgressiveMesh, declared_sizes: list[int] | None = None,
               color_levels: bool = False) -> None:
    """Drive a decoder and translate each event into OBJA lines: one ``v`` line,
    d-2 ``ef`` lines (reused patch faces) and 2 ``f`` lines per vertex.

    declared_sizes: cumulative sizes (bytes) declared with an ``s`` line after M0
        and after each level (OBJA instruction used to evaluate the bit rate);
        None to declare nothing.
    color_levels: color the faces created or edited at each level (``fc`` lines).
    """
    q = pm.quantizer
    digits = max(0, math.ceil(-math.log10(q.step)) + 1)   # just enough decimals for the step

    def coords(p: np.ndarray) -> tuple[float, float, float]:
        return tuple(round(float(x), digits) for x in q.dequantize(p))

    decoder = Decoder(pm)
    with open(path, "w") as stream:
        out = make_output(stream)
        mapping = getattr(out, "face_mapping", None)        # OBJA index of every face

        def color(fid, level: int) -> None:
            if color_levels and mapping is not None:
                r, g, b = LEVEL_COLORS[level % len(LEVEL_COLORS)] if level else LEVEL_COLORS[0]
                print(f"fc {mapping[fid] + 1} {r} {g} {b}", file=stream)

        def declare(level: int) -> None:
            if declared_sizes is not None:
                print(f"s {declared_sizes[level]}", file=stream)

        for v, p in enumerate(pm.base_positions):
            out.add_vertex(v, coords(p))
        for fid, face in decoder.mesh.faces.items():
            out.add_face(fid, Face(*face))
            color(fid, 0)
        for i, face in enumerate(pm.fixed_faces):          # faces set aside, never edited
            out.add_face(("fixed", i), Face(*(int(x) for x in face)))
            color(("fixed", i), 0)
        declare(0)
        while not decoder.done:
            level = decoder.level + 1
            for ref in decoder.step():
                out.add_vertex(ref.vertex, coords(ref.position))
                for fid, face, is_new in ref.faces:
                    (out.add_face if is_new else out.edit_face)(fid, Face(*face))
                    color(fid, level)
            declare(level)


def replay_obja(path: str, snapshots: int = 0, at_declared_sizes: bool = False) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Execute an OBJA file.

    Yields ``(bytes read, vertices, visible faces)`` at ``snapshots`` evenly
    spaced points, then once at the end. With ``at_declared_sizes``, yields
    ``(declared size, vertices, faces)`` at every ``s`` line instead.
    """
    with open(path, "rb") as f:
        lines = f.read().splitlines(keepends=True)
    marks = {round(i * len(lines) / snapshots) for i in range(1, snapshots)} if snapshots > 1 else set()
    vertices: list[list[float]] = []
    faces: list[list[int] | None] = []
    read = 0

    def visible_faces() -> np.ndarray:
        n = len(vertices)
        # a face that references a vertex not created yet is skipped in the snapshot
        return np.array([x for x in faces if x is not None and max(x) < n], dtype=np.int64).reshape(-1, 3)

    def state() -> tuple[int, np.ndarray, np.ndarray]:
        return read, np.array(vertices, dtype=np.float64).reshape(-1, 3), visible_faces()

    for i, raw in enumerate(lines, 1):
        read += len(raw)
        parts = raw.split()
        if parts:
            op = parts[0]
            if op == b"s" and at_declared_sizes:
                yield int(parts[1]), np.array(vertices, dtype=np.float64).reshape(-1, 3), visible_faces()
                continue
            if op == b"v":
                vertices.append([float(x) for x in parts[1:4]])
            elif op == b"f":
                faces.append([int(x.split(b"/")[0]) - 1 for x in parts[1:4]])
            elif op == b"ef":
                faces[int(parts[1]) - 1] = [int(x) - 1 for x in parts[2:5]]
            elif op == b"df":
                faces[int(parts[1]) - 1] = None
            elif op == b"ev":
                vertices[int(parts[1]) - 1] = [float(x) for x in parts[2:5]]
            elif op == b"tv":
                idx = int(parts[1]) - 1
                vertices[idx] = [a + float(b) for a, b in zip(vertices[idx], parts[2:5])]
        if i in marks and not at_declared_sizes:
            yield state()
    if not at_declared_sizes:
        yield state()
