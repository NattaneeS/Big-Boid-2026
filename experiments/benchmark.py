"""
benchmark.py — Scaling Test: Baseline vs Proposed
Tests n = 100, 500, 1000, 2000, 5000, 10000 boids
Outputs: experiments/results/runtime.csv and plots.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from algorithms.baseline import NaiveBoids
from algorithms.proposed import SpatialBoids

SIZES = [100, 500, 1000, 2000, 5000, 10000]
WARMUP = 3
RUNS = 10
WIDTH, HEIGHT = 800, 600
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def benchmark_sim(SimClass, n, runs=RUNS, warmup=WARMUP):
    sim = SimClass(n, WIDTH, HEIGHT)
    for _ in range(warmup):
        sim.step()
    times = []
    for _ in range(runs):
        t = sim.step()
        times.append(t)
    return np.mean(times), np.std(times)


print("=" * 60)
print("  Boids Scaling Benchmark")
print("  Baseline: Naïve O(n²)   |   Proposed: Spatial Hash O(n)")
print("=" * 60)

records = []
for n in SIZES:
    print(f"\n  n = {n:>6} boids", end="", flush=True)

    # Skip very large n for baseline (too slow)
    if n <= 2000:
        mean_b, std_b = benchmark_sim(NaiveBoids, n)
        print(f"  Baseline: {mean_b:7.2f} ± {std_b:.2f} ms", end="", flush=True)
    else:
        mean_b, std_b = np.nan, np.nan
        print(f"  Baseline: {'SKIP (>2k)':>13}", end="", flush=True)

    mean_p, std_p = benchmark_sim(SpatialBoids, n)
    print(f"  Proposed: {mean_p:7.2f} ± {std_p:.2f} ms", end="", flush=True)

    speedup = mean_b / mean_p if not np.isnan(mean_b) else np.nan
    if not np.isnan(speedup):
        print(f"  Speedup: {speedup:.1f}×", end="")

    records.append({
        "n": n,
        "baseline_mean_ms": round(mean_b, 3) if not np.isnan(mean_b) else None,
        "baseline_std_ms": round(std_b, 3) if not np.isnan(std_b) else None,
        "proposed_mean_ms": round(mean_p, 3),
        "proposed_std_ms": round(std_p, 3),
        "speedup": round(speedup, 2) if not np.isnan(speedup) else None,
        "baseline_fps": round(1000 / mean_b, 1) if not np.isnan(mean_b) else None,
        "proposed_fps": round(1000 / mean_p, 1),
    })

print("\n")
df = pd.DataFrame(records)
csv_path = os.path.join(OUT_DIR, "runtime.csv")
df.to_csv(csv_path, index=False)
print(f"  Saved → {csv_path}")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor("#0d0d0d")
for ax in axes:
    ax.set_facecolor("#141414")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

ns = df["n"].values
b_ms = df["baseline_mean_ms"].values.astype(float)
p_ms = df["proposed_mean_ms"].values.astype(float)
b_fps = df["baseline_fps"].values.astype(float)
p_fps = df["proposed_fps"].values.astype(float)
speedup = df["speedup"].values.astype(float)

valid = ~np.isnan(b_ms)

# 1. Runtime ms/frame
ax = axes[0]
ax.plot(ns[valid], b_ms[valid], "o-", color="#ff6b6b", lw=2, ms=6, label="Baseline O(n²)")
ax.plot(ns, p_ms, "s-", color="#6bffd8", lw=2, ms=6, label="Proposed O(n)")
ax.set_xlabel("Number of Boids (n)")
ax.set_ylabel("ms / frame")
ax.set_title("Runtime per Frame")
ax.set_xscale("log")
ax.set_yscale("log")
ax.legend(facecolor="#1a1a1a", labelcolor="white", edgecolor="#444")
ax.grid(True, alpha=0.2, color="white")

# 2. FPS
ax = axes[1]
ax.plot(ns[valid], b_fps[valid], "o-", color="#ff6b6b", lw=2, ms=6, label="Baseline")
ax.plot(ns, p_fps, "s-", color="#6bffd8", lw=2, ms=6, label="Proposed")
ax.axhline(30, color="#fdcb6e", ls="--", lw=1.5, label="30 FPS target")
ax.axhline(60, color="#a29bfe", ls="--", lw=1.5, label="60 FPS target")
ax.set_xlabel("Number of Boids (n)")
ax.set_ylabel("FPS")
ax.set_title("Frames Per Second")
ax.set_xscale("log")
ax.legend(facecolor="#1a1a1a", labelcolor="white", edgecolor="#444")
ax.grid(True, alpha=0.2, color="white")

# 3. Speedup
ax = axes[2]
ax.bar(ns[valid].astype(str), speedup[valid], color="#6bffd8", alpha=0.85, edgecolor="#0d0d0d")
for i, (x, v) in enumerate(zip(ns[valid], speedup[valid])):
    if not np.isnan(v):
        ax.text(i, v + 0.2, f"{v:.1f}×", ha="center", color="white", fontsize=9, fontweight="bold")
ax.set_xlabel("Number of Boids (n)")
ax.set_ylabel("Speedup (×)")
ax.set_title("Speedup: Proposed / Baseline")
ax.grid(True, alpha=0.2, color="white", axis="y")

plt.tight_layout(pad=2)
plot_path = os.path.join(OUT_DIR, "plots.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
print(f"  Saved → {plot_path}")
plt.show()

print("\n  Done! Summary:")
print(df[["n", "baseline_mean_ms", "proposed_mean_ms", "speedup", "proposed_fps"]].to_string(index=False))
