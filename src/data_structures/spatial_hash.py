"""
spatial_hash.py — Uniform Grid Spatial Hashing for 2D
Average O(1) insert and neighbor query per boid → O(n) total per frame.
"""

import numpy as np
from collections import defaultdict


class SpatialHash:
    """
    2D spatial hash grid.
    Each cell covers (cell_size × cell_size) world units.
    Neighbor query checks the 3×3 surrounding cells only.
    """

    def __init__(self, cell_size: float, width: float, height: float):
        self.cell_size = cell_size
        self.width = width
        self.height = height
        self.cols = int(np.ceil(width / cell_size))
        self.rows = int(np.ceil(height / cell_size))
        self.table: dict[tuple[int, int], list[int]] = defaultdict(list)

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        cx = int(x / self.cell_size) % self.cols
        cy = int(y / self.cell_size) % self.rows
        return cx, cy

    def clear(self):
        self.table.clear()

    def insert(self, idx: int, x: float, y: float):
        self.table[self._cell(x, y)].append(idx)

    def build(self, positions: np.ndarray):
        """Bulk insert all boids. O(n)."""
        self.clear()
        for i, (x, y) in enumerate(positions):
            self.table[self._cell(x, y)].append(i)

    def query_neighbors(self, x: float, y: float) -> list[int]:
        """Return indices of all boids in 3×3 surrounding cells."""
        cx, cy = self._cell(x, y)
        candidates = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                ncx = (cx + dx) % self.cols
                ncy = (cy + dy) % self.rows
                candidates.extend(self.table.get((ncx, ncy), []))
        return candidates
