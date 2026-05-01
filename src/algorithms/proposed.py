"""
proposed.py — Boids with Spatial Hashing + fully vectorised NumPy rules
              + Symplectic Euler + Adaptive Timestep

Key improvement: instead of a Python loop over candidates,
we use NumPy distance masks on grid-filtered candidates → much faster.

Average time complexity: O(n · k) where k = avg neighbours per cell (small constant)
"""

import numpy as np
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data_structures.spatial_hash import SpatialHash


class SpatialBoids:
    """
    Improved Boids:
    1. Spatial Hashing  → prune search space from O(n) to O(k) per boid
    2. Vectorised NumPy → batch operations, no inner Python loop per neighbour
    3. Symplectic Euler → better energy conservation than Forward Euler
    4. Adaptive dt      → prevents numerical blow-up at high density

    Args:
        cell_size: Grid cell size in world units. Optimal = perception_radius.
                   Larger cells → more candidates per query (slower, approaches O(n²)).
                   Smaller cells → fewer candidates but more cells to check.
                   Defaults to perception_radius (60.0).
    """

    def __init__(self, n: int, width: float = 800, height: float = 600,
                 seed: int = 42, cell_size: float = None):
        rng = np.random.default_rng(seed)
        self.n = n
        self.width = width
        self.height = height

        self.positions = rng.uniform([0, 0], [width, height], (n, 2))
        angles = rng.uniform(0, 2 * np.pi, n)
        speed  = rng.uniform(1.5, 3.0, n)
        self.velocities = np.stack(
            [np.cos(angles) * speed, np.sin(angles) * speed], axis=1
        )

        self.max_speed = 4.0
        self.min_speed = 1.0
        self.perception_radius = 60.0
        self.separation_radius = 20.0

        self.w_separation = 1.5
        self.w_alignment  = 1.0
        self.w_cohesion   = 1.0

        self.cell_size = cell_size if cell_size is not None else self.perception_radius

        self.grid = SpatialHash(
            cell_size=self.cell_size,
            width=width,
            height=height,
        )

        self.max_dt = 0.15
        self.min_dt = 0.02
        self.last_frame_time = 0.0

    def set_cell_size(self, cell_size: float):
        """Hot-swap the grid cell size (rebuilds the SpatialHash)."""
        self.cell_size = float(cell_size)
        self.grid = SpatialHash(
            cell_size=self.cell_size,
            width=self.width,
            height=self.height,
        )

    def _adaptive_dt(self) -> float:
        max_v = float(np.linalg.norm(self.velocities, axis=1).max()) + 1e-9
        safe  = 0.5 * self.perception_radius / max_v
        return float(np.clip(safe, self.min_dt, self.max_dt))

    def _wrap_diff(self, d: np.ndarray) -> np.ndarray:
        d[:, 0] -= self.width  * np.round(d[:, 0] / self.width)
        d[:, 1] -= self.height * np.round(d[:, 1] / self.height)
        return d

    def step(self, dt: float = None) -> float:
        t0 = time.perf_counter()
        if dt is None:
            dt = self._adaptive_dt()

        self.grid.build(self.positions)

        acc = np.zeros((self.n, 2))
        pr2 = self.perception_radius ** 2
        sr2 = self.separation_radius ** 2

        for i in range(self.n):
            cands = np.array(
                self.grid.query_neighbors(self.positions[i, 0], self.positions[i, 1]),
                dtype=np.intp,
            )
            cands = cands[cands != i]
            if cands.size == 0:
                continue

            diffs = self.positions[cands] - self.positions[i]
            self._wrap_diff(diffs)
            dist2 = (diffs ** 2).sum(axis=1)

            near_mask  = dist2 < pr2
            close_mask = dist2 < sr2

            if near_mask.any():
                nd = diffs[near_mask]
                acc[i] += (
                    self.velocities[cands[near_mask]].mean(axis=0) - self.velocities[i]
                ) * self.w_alignment
                acc[i] += nd.mean(axis=0) * 0.01 * self.w_cohesion

            if close_mask.any():
                cd  = diffs[close_mask]
                cd2 = dist2[close_mask, None] + 1e-9
                acc[i] -= (cd / cd2).sum(axis=0) * self.w_separation

        # Symplectic Euler
        self.velocities += acc * dt
        speeds = np.linalg.norm(self.velocities, axis=1, keepdims=True)
        self.velocities *= (
            np.clip(speeds, self.min_speed, self.max_speed) / (speeds + 1e-9)
        )
        self.positions  += self.velocities * dt
        self.positions[:, 0] %= self.width
        self.positions[:, 1] %= self.height

        self.last_frame_time = (time.perf_counter() - t0) * 1000
        return self.last_frame_time

    def get_state(self):
        return self.positions.copy(), self.velocities.copy()