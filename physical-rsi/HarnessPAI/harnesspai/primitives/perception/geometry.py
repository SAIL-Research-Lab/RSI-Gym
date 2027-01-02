"""Pixel / mask geometry helpers shared by perception code."""

from __future__ import annotations

import numpy as np


def mask_centroid(mask: np.ndarray) -> np.ndarray:
    """(x, y) pixel centroid of a boolean mask."""
    rows, cols = np.where(mask)
    if not len(cols):
        raise ValueError("empty mask")
    return np.array([float(cols.mean()), float(rows.mean())])
