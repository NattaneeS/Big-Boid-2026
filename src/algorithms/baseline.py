"""
baseline.py — Naïve Boids Simulation (Reynolds 1987)
Neighbor search: O(n²) per frame
Integration: Forward Euler
"""

import numpy as np
import time


class NaiveBoids:
    """
    Classic Boids with brute-force neighbor search.
    Time complexity: O(n²) per frame (checks every pair).
    """

    def __init__(self, n: int, width: float = 800, height: float = 600, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.n = n
        self.width = width
        self.height = height

        # State: positions and velocities
        self.positions = rng.uniform([0, 0], [width, height], (n, 2))
        angles = rng.uniform(0, 2 * np.pi, n)
        speed = rng.uniform(1.5, 3.0, n)
        self.velocities = np.stack([np.cos(angles) * speed, np.sin(angles) * speed], axis=1)

        # Boids parameters
        self.max_speed = 4.0
        self.min_speed = 1.0
        self.perception_radius = 60.0
        self.separation_radius = 20.0

        # Rule weights
        self.w_separation = 1.5
        self.w_alignment = 1.0
        self.w_cohesion = 1.0

        # Stats
        self.last_frame_time = 0.0

    def _get_neighbors(self, i: int):
        """Naïve O(n) neighbor search for boid i (called n times → O(n²) total)."""
        diffs = self.positions - self.positions[i]
        # Wrap-around distance
        diffs[:, 0] = np.where(diffs[:, 0] > self.width / 2, diffs[:, 0] - self.width, diffs[:, 0])
        diffs[:, 0] = np.where(diffs[:, 0] < -self.width / 2, diffs[:, 0] + self.width, diffs[:, 0])
        diffs[:, 1] = np.where(diffs[:, 1] > self.height / 2, diffs[:, 1] - self.height, diffs[:, 1])
        diffs[:, 1] = np.where(diffs[:, 1] < -self.height / 2, diffs[:, 1] + self.height, diffs[:, 1])
        dists = np.linalg.norm(diffs, axis=1)
        mask = (dists < self.perception_radius) & (dists > 0)
        close_mask = (dists < self.separation_radius) & (dists > 0)
        return mask, close_mask, diffs, dists

    def step(self, dt: float = 0.1) -> float:
        """Update all boids one timestep. Returns elapsed wall-clock time (ms)."""
        t0 = time.perf_counter()

        new_velocities = self.velocities.copy()

        for i in range(self.n):
            mask, close_mask, diffs, dists = self._get_neighbors(i)

            steer = np.zeros(2)

            # --- Separation ---
            if close_mask.any():
                close_diffs = diffs[close_mask]
                close_dists = dists[close_mask, None] + 1e-9
                steer -= (close_diffs / close_dists).sum(axis=0) * self.w_separation

            # --- Alignment ---
            if mask.any():
                avg_vel = self.velocities[mask].mean(axis=0)
                steer += (avg_vel - self.velocities[i]) * self.w_alignment

                # --- Cohesion ---
                avg_pos = self.positions[mask].mean(axis=0)
                to_center = avg_pos - self.positions[i]
                steer += to_center * 0.01 * self.w_cohesion

            new_velocities[i] += steer * dt

        # Clamp speed
        speeds = np.linalg.norm(new_velocities, axis=1, keepdims=True)
        speeds = np.clip(speeds, self.min_speed, self.max_speed)
        norms = np.linalg.norm(new_velocities, axis=1, keepdims=True) + 1e-9
        self.velocities = new_velocities / norms * speeds

        # Forward Euler integration
        self.positions += self.velocities * dt

        # Wrap around borders
        self.positions[:, 0] %= self.width
        self.positions[:, 1] %= self.height

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.last_frame_time = elapsed_ms
        return elapsed_ms

    def get_state(self):
        return self.positions.copy(), self.velocities.copy()
