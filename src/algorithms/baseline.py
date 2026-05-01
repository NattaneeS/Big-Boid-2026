"""
baseline.py — Naïve Boids (Baseline)
All-pairs O(n²) neighbour search + Forward Euler integration.
Used as the performance reference against the spatial-hash proposed approach.
"""

import numpy as np
import time


class NaiveBoids:
    """
    Baseline Boids simulation.
    - Neighbour search: brute-force all-pairs  → O(n²) per frame
    - Integration:      Forward Euler
    """

    def __init__(self, n: int, width: float = 800, height: float = 600, seed: int = 42):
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
        self.perception_radius  = 60.0
        self.separation_radius  = 20.0

        self.w_separation = 1.5
        self.w_alignment  = 1.0
        self.w_cohesion   = 1.0

        self.dt = 0.1
        self.last_frame_time = 0.0

    def _wrap_diff(self, d: np.ndarray) -> np.ndarray:
        """Shortest-path difference under toroidal (wrap-around) boundary."""
        d[:, 0] -= self.width  * np.round(d[:, 0] / self.width)
        d[:, 1] -= self.height * np.round(d[:, 1] / self.height)
        return d

    def step(self, dt: float = None) -> float:
        """Advance one timestep. Returns elapsed wall-clock ms."""
        t0 = time.perf_counter()
        if dt is None:
            dt = self.dt

        pr2 = self.perception_radius ** 2
        sr2 = self.separation_radius ** 2

        acc = np.zeros((self.n, 2))

        for i in range(self.n):
            diffs = self.positions - self.positions[i]   # (n, 2)
            self._wrap_diff(diffs)
            dist2 = (diffs ** 2).sum(axis=1)             # (n,)

            # Exclude self
            near_mask  = (dist2 < pr2) & (dist2 > 0)
            close_mask = (dist2 < sr2) & (dist2 > 0)

            if near_mask.any():
                # Alignment: steer toward average velocity of neighbours
                acc[i] += (
                    self.velocities[near_mask].mean(axis=0) - self.velocities[i]
                ) * self.w_alignment
                # Cohesion: steer toward centre of mass of neighbours
                acc[i] += diffs[near_mask].mean(axis=0) * 0.01 * self.w_cohesion

            if close_mask.any():
                # Separation: steer away from too-close neighbours
                cd  = diffs[close_mask]
                cd2 = dist2[close_mask, None] + 1e-9
                acc[i] -= (cd / cd2).sum(axis=0) * self.w_separation

        # Forward Euler integration
        self.velocities += acc * dt
        speeds = np.linalg.norm(self.velocities, axis=1, keepdims=True)
        self.velocities *= (
            np.clip(speeds, self.min_speed, self.max_speed) / (speeds + 1e-9)
        )
        self.positions += self.velocities * dt
        self.positions[:, 0] %= self.width
        self.positions[:, 1] %= self.height

        self.last_frame_time = (time.perf_counter() - t0) * 1000
        return self.last_frame_time

    def get_state(self):
        return self.positions.copy(), self.velocities.copy()