"""
test_simulation.py — Unit tests for Boids baseline and proposed
Run: pytest tests/test_simulation.py -v
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from algorithms.baseline import NaiveBoids
from algorithms.proposed import SpatialBoids
from data_structures.spatial_hash import SpatialHash


class TestSpatialHash:
    def test_insert_and_query(self):
        sh = SpatialHash(cell_size=50, width=400, height=300)
        sh.insert(0, 25, 25)
        sh.insert(1, 26, 26)
        sh.insert(2, 200, 200)
        result = sh.query_neighbors(25, 25)
        assert 0 in result and 1 in result
        assert 2 not in result

    def test_wrap_around(self):
        sh = SpatialHash(cell_size=50, width=100, height=100)
        sh.insert(0, 2, 2)
        sh.insert(1, 98, 98)
        # Both near the corner, should appear in each other's neighbourhood
        r0 = sh.query_neighbors(2, 2)
        assert 1 in r0

    def test_build(self):
        positions = np.array([[10, 20], [30, 40], [200, 200]], dtype=float)
        sh = SpatialHash(cell_size=50, width=400, height=300)
        sh.build(positions)
        result = sh.query_neighbors(10, 20)
        assert 0 in result and 1 in result


class TestNaiveBoids:
    def test_init_shape(self):
        sim = NaiveBoids(50, 400, 300)
        assert sim.positions.shape == (50, 2)
        assert sim.velocities.shape == (50, 2)

    def test_step_returns_positive_time(self):
        sim = NaiveBoids(50, 400, 300)
        t = sim.step()
        assert t > 0

    def test_positions_wrap(self):
        sim = NaiveBoids(50, 400, 300)
        for _ in range(100):
            sim.step()
        assert sim.positions[:, 0].min() >= 0
        assert sim.positions[:, 0].max() < 400
        assert sim.positions[:, 1].min() >= 0
        assert sim.positions[:, 1].max() < 300

    def test_speed_clamped(self):
        sim = NaiveBoids(50, 400, 300)
        for _ in range(20):
            sim.step()
        speeds = np.linalg.norm(sim.velocities, axis=1)
        assert speeds.min() >= sim.min_speed - 0.01
        assert speeds.max() <= sim.max_speed + 0.01


class TestSpatialBoids:
    def test_init_shape(self):
        sim = SpatialBoids(50, 400, 300)
        assert sim.positions.shape == (50, 2)

    def test_step_returns_positive_time(self):
        sim = SpatialBoids(50, 400, 300)
        t = sim.step()
        assert t > 0

    def test_positions_wrap(self):
        sim = SpatialBoids(50, 400, 300)
        for _ in range(100):
            sim.step()
        assert sim.positions[:, 0].min() >= 0
        assert sim.positions[:, 0].max() < 400

    def test_speed_clamped(self):
        sim = SpatialBoids(50, 400, 300)
        for _ in range(20):
            sim.step()
        speeds = np.linalg.norm(sim.velocities, axis=1)
        assert speeds.max() <= sim.max_speed + 0.01

    def test_proposed_faster_than_baseline(self):
        """Proposed should be faster for n=500 on average."""
        n = 500
        b = NaiveBoids(n, 800, 600)
        p = SpatialBoids(n, 800, 600)
        t_b = np.mean([b.step() for _ in range(10)])
        t_p = np.mean([p.step() for _ in range(10)])
        assert t_p < t_b, f"Expected proposed ({t_p:.2f}ms) < baseline ({t_b:.2f}ms)"


class TestBehavioural:
    def test_same_seed_same_start(self):
        b1 = NaiveBoids(20, 400, 300, seed=99)
        b2 = NaiveBoids(20, 400, 300, seed=99)
        np.testing.assert_array_equal(b1.positions, b2.positions)

    def test_weight_zero_separation_no_crash(self):
        sim = SpatialBoids(100, 400, 300)
        sim.w_separation = 0.0
        for _ in range(10):
            sim.step()  # should not raise
