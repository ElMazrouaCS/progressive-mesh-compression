"""Compact binary stream of a ProgressiveMesh (``.pmc`` file).

Layout (little-endian)::

    magic "PMC3" | quantizer | num_vertices, n0, m0, number of levels
    block(zlib M0 positions, uint16) | block(zlib M0 faces, uint32)
    block(zlib faces set aside, uint32; empty if the mesh is a manifold)
    for each level: block(scheme byte + zlib labels) | block(Huffman residuals)

where ``block = 4-byte length + payload``. The number of labels of a level is
not stored: every reinserted vertex adds 2 faces, so the decoder recomputes it.
"""
from __future__ import annotations

import heapq
import struct
import zlib
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from coloring import pack_labels, unpack_labels
from io_utils import Quantizer
from levels import Level, ProgressiveMesh

MAGIC = b"PMC3"
COUNTS = struct.Struct("<IIIH")
U32 = struct.Struct("<I")


# -------------------------------------------------------- variable integers
def _zigzag(n: int) -> int:
    """Signed -> unsigned integer: 0, -1, 1, -2, 2 ... -> 0, 1, 2, 3, 4 ..."""
    return 2 * n if n >= 0 else -2 * n - 1


def _unzigzag(z: int) -> int:
    return z // 2 if z % 2 == 0 else -(z + 1) // 2


def _put_varint(out: bytearray, n: int) -> None:
    """Write n with 7 payload bits per byte; the high bit means "more bytes follow"."""
    while True:
        byte = n & 0x7F
        n >>= 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return


def _get_varint(data: bytes, pos: int) -> tuple[int, int]:
    n = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        n |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return n, pos


# ------------------------------------------------------------------ Huffman
def _code_lengths(freq: Counter) -> dict[int, int]:
    """Huffman code lengths: at each step the two least frequent groups are
    merged, and every symbol in them goes one level deeper in the tree."""
    if len(freq) == 1:
        return {next(iter(freq)): 1}
    heap = [(f, i, [s]) for i, (s, f) in enumerate(sorted(freq.items()))]
    heapq.heapify(heap)
    lengths = dict.fromkeys(freq, 0)
    tie = len(heap)
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2:
            lengths[s] += 1
        heapq.heappush(heap, (f1 + f2, tie, s1 + s2))
        tie += 1
    return lengths


def _canonical_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    """Symbol -> (code, length) with canonical assignment, so only the lengths
    need to be transmitted."""
    codes, code, prev = {}, 0, 0
    for sym, length in sorted(lengths.items(), key=lambda t: (t[1], t[0])):
        code <<= length - prev
        codes[sym] = (code, length)
        code += 1
        prev = length
    return codes


def huffman_encode(values: np.ndarray) -> bytes:
    """Value count, table of (zigzag symbol, length), then the concatenated codes."""
    values = [int(x) for x in np.asarray(values).reshape(-1)]
    out = bytearray()
    _put_varint(out, len(values))
    if not values:
        return bytes(out)
    lengths = _code_lengths(Counter(values))
    _put_varint(out, len(lengths))
    for sym, length in sorted(lengths.items(), key=lambda t: (t[1], t[0])):
        _put_varint(out, _zigzag(sym))
        out.append(length)
    codes = _canonical_codes(lengths)
    bits = "".join(format(codes[v][0], f"0{codes[v][1]}b") for v in values)
    bits += "0" * (-len(bits) % 8)
    out += int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""
    return bytes(out)


def huffman_decode(data: bytes) -> np.ndarray:
    """Read the table back, then the bits one by one until the announced count is reached."""
    count, pos = _get_varint(data, 0)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    n_sym, pos = _get_varint(data, pos)
    lengths = {}
    for _ in range(n_sym):
        z, pos = _get_varint(data, pos)
        lengths[_unzigzag(z)] = data[pos]
        pos += 1
    decode_table = {(length, code): sym for sym, (code, length) in _canonical_codes(lengths).items()}
    payload = data[pos:]
    bits = format(int.from_bytes(payload, "big"), f"0{8 * len(payload)}b") if payload else ""
    values, code, length, i = [], 0, 0, 0
    while len(values) < count:
        code = (code << 1) | (bits[i] == "1")
        length += 1
        i += 1
        sym = decode_table.get((length, code))
        if sym is not None:
            values.append(sym)
            code = length = 0
    return np.array(values, dtype=np.int64)


# ------------------------------------------------------------------- stream
@dataclass
class StreamStats:
    """Size in bytes of every part of the stream, level by level."""
    header_bytes: int = 0
    base_bytes: int = 0
    connectivity_bytes: list[int] = field(default_factory=list)
    geometry_bytes: list[int] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return self.header_bytes + self.base_bytes + sum(self.connectivity_bytes) + sum(self.geometry_bytes)

    def cumulative_bits(self) -> list[int]:
        """Bits received after the base mesh, then after each level."""
        acc = 8 * (self.header_bytes + self.base_bytes)
        out = [acc]
        for c, g in zip(self.connectivity_bytes, self.geometry_bytes):
            acc += 8 * (c + g)
            out.append(acc)
        return out


def _block(payload: bytes) -> bytes:
    return U32.pack(len(payload)) + payload


def encode(pm: ProgressiveMesh) -> tuple[bytes, StreamStats]:
    """Write the binary stream and also return the size of each part."""
    stats = StreamStats()
    header = MAGIC + pm.quantizer.to_bytes() + COUNTS.pack(
        pm.num_vertices, len(pm.base_positions), len(pm.base_faces), len(pm.levels))
    base = _block(zlib.compress(pm.base_positions.astype("<u2").tobytes(), 9)) \
        + _block(zlib.compress(pm.base_faces.astype("<u4").tobytes(), 9)) \
        + _block(zlib.compress(pm.fixed_faces.astype("<u4").tobytes(), 9))
    stats.header_bytes, stats.base_bytes = len(header), len(base)
    parts = [header, base]
    for level in pm.levels:
        conn = _block(bytes([level.scheme]) + zlib.compress(pack_labels(level.labels, level.scheme), 9))
        geom = _block(huffman_encode(level.residuals))
        stats.connectivity_bytes.append(len(conn))
        stats.geometry_bytes.append(len(geom))
        parts += [conn, geom]
    return b"".join(parts), stats


def decode(data: bytes) -> ProgressiveMesh:
    """Read a binary stream back (without ``vertex_order``, which is never sent)."""
    if data[:4] != MAGIC:
        raise ValueError("not a PMC3 stream")
    pos = 4
    quantizer = Quantizer.from_bytes(data[pos:pos + Quantizer.HEADER.size])
    pos += Quantizer.HEADER.size
    num_vertices, n0, m0, num_levels = COUNTS.unpack_from(data, pos)
    pos += COUNTS.size

    def read_block() -> bytes:
        nonlocal pos                    # read cursor of the enclosing function
        (length,) = U32.unpack_from(data, pos)
        pos += U32.size + length
        return data[pos - length:pos]

    base_positions = np.frombuffer(zlib.decompress(read_block()), "<u2").astype(np.int64).reshape(n0, 3)
    base_faces = np.frombuffer(zlib.decompress(read_block()), "<u4").astype(np.int64).reshape(m0, 3)
    fixed_faces = np.frombuffer(zlib.decompress(read_block()), "<u4").astype(np.int64).reshape(-1, 3)
    levels, num_faces = [], m0
    for _ in range(num_levels):
        conn = read_block()
        scheme = conn[0]
        labels = unpack_labels(zlib.decompress(conn[1:]), num_faces, scheme)
        residuals = huffman_decode(read_block()).reshape(-1, 3)
        levels.append(Level(scheme, labels, residuals))
        num_faces += 2 * len(residuals)
    return ProgressiveMesh(quantizer, base_positions, base_faces, levels, num_vertices, fixed_faces)
