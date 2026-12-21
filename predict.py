"""Geometric prediction of a removed vertex from the boundary of its patch.

Everything is computed on integers: encoder and decoder get exactly the same
prediction, so no error accumulates from one level to the next.
"""
from __future__ import annotations

import numpy as np


def predict(boundary_positions: np.ndarray) -> np.ndarray:
    """Barycenter of the boundary, rounded to the nearest integer: floor((2s + d) / 2d)."""
    pts = np.asarray(boundary_positions, dtype=np.int64)
    d = len(pts)
    return np.floor_divide(2 * pts.sum(axis=0) + d, 2 * d)


def residual(position: np.ndarray, boundary_positions: np.ndarray) -> np.ndarray:
    """Encoder side: actual position minus prediction."""
    return np.asarray(position, dtype=np.int64) - predict(boundary_positions)


def reconstruct(boundary_positions: np.ndarray, res: np.ndarray) -> np.ndarray:
    """Decoder side: prediction plus residual."""
    return predict(boundary_positions) + np.asarray(res, dtype=np.int64)
