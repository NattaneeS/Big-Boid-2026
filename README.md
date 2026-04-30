# Boids Flocking Simulation — Baseline vs Proposed

> **Computer Animation Project** | เทอมปลาย 2568

---

## Problem

Simulating realistic flocking behaviour (birds, fish, crowds) in real-time requires
checking every boid against every other boid — a naïve **O(n²)** bottleneck that
breaks down past ~500 agents at interactive frame rates.

---

## Approach

| | Baseline | Proposed |
|---|---|---|
| **Algorithm** | Naïve Boids (Reynolds 1987) | Boids + Uniform Grid Spatial Hash |
| **Complexity** | O(n²) per frame | O(n·k), k ≈ const |
| **Integration** | Forward Euler | Symplectic Euler |
| **Timestep** | Fixed | Adaptive (velocity-based) |
| **Separation rule** | Linear repulsion | Inverse-square repulsion |

---

## Results

| n | Baseline (ms) | Proposed (ms) | Speedup | Proposed FPS |
|--:|--:|--:|--:|--:|
| 100 | 9.6 | 8.1 | 1.2× | 123 |
| 500 | 61.1 | 43.9 | 1.4× | 23 |
| 1000 | 166.2 | 105.5 | 1.6× | 9.5 |
| 2000 | 486.2 | 225.8 | **2.2×** | 4.4 |

- Speedup scales with n (the larger the flock, the greater the gain)
- Proposed maintains better velocity stability due to Symplectic Euler

---

## Demo

![Boids comparison](demo/boids_comparison.gif)

---

## How to Run

```bash
pip install -r requirements.txt

# Interactive side-by-side demo (sliders to tune weights live)
python src/main.py

# Scaling benchmark → experiments/results/
python experiments/benchmark.py

# Save animation GIF
python visualization/animate_results.py --n 300 --frames 120 --out demo/boids.gif
```

---

## Project Structure

```
boids-project/
├── src/
│   ├── main.py                    # Interactive demo with sliders
│   ├── algorithms/
│   │   ├── baseline.py            # Naïve O(n²) Boids
│   │   └── proposed.py            # Spatial Hash O(n) Boids
│   └── data_structures/
│       └── spatial_hash.py        # Uniform grid spatial hash
├── experiments/
│   ├── benchmark.py               # Scaling test script
│   └── results/
│       ├── runtime.csv
│       └── plots.png
├── visualization/
│   └── animate_results.py         # Save GIF/MP4
├── demo/
│   └── boids_comparison.gif
├── tests/
│   └── test_simulation.py
└── requirements.txt
```

---

## Keywords

Boids, Flocking Simulation, Spatial Hashing, Position-Based Dynamics, Real-time Animation
