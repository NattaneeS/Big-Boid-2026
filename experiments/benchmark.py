"""
benchmark.py — Grid-Size Sweep: Baseline vs Proposed at n = 1000 boids
Tests how spatial-hash cell_size affects per-frame runtime.

Cell sizes sweep from boid size (1 wu) up to world-size (degenerate).
Outputs: results/gridsize_runtime.csv  and  results/gridsize_plots.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from algorithms.baseline import NaiveBoids
from algorithms.proposed import SpatialBoids

# ── Experiment parameters ──────────────────────────────────────────────────────
N_BOIDS = 1000
WIDTH, HEIGHT = 800, 600

BOID_SIZE    = 1.0          # lower bound for cell_size sweep
PERCEPTION_R = 60.0         # must match SpatialBoids.perception_radius
WORLD_SIZE   = max(WIDTH, HEIGHT)   # upper bound (degenerate: one giant cell)

NUM_LOGSPACE = 20           # number of log-spaced points between bounds

CELL_SIZES = np.unique(
    np.round(
        np.logspace(
            np.log10(BOID_SIZE),
            np.log10(WORLD_SIZE),
            NUM_LOGSPACE,
        )
    ).astype(int)
)
# Guarantee both endpoints are included
CELL_SIZES = sorted(set([int(BOID_SIZE)] + CELL_SIZES.tolist() + [int(WORLD_SIZE)]))

WARMUP = 3
RUNS   = 10

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


# ── Benchmark helper ──────────────────────────────────────────────────────────
def bench(sim, runs=RUNS, warmup=WARMUP):
    for _ in range(warmup):
        sim.step()
    times = [sim.step() for _ in range(runs)]
    return float(np.mean(times)), float(np.std(times))


# ── Run baseline once (independent of cell_size) ──────────────────────────────
print("=" * 68)
print(f"  Grid-Size Sweep Benchmark  |  n = {N_BOIDS} boids")
print(f"  Baseline: Naïve O(n²)   |  Proposed: Spatial Hash @ varying cell_size")
print("=" * 68)

print(f"\n  Running Baseline (naïve, cell_size N/A) … ", end="", flush=True)
sim_base = NaiveBoids(N_BOIDS, WIDTH, HEIGHT)
baseline_mean, baseline_std = bench(sim_base)
print(f"{baseline_mean:.2f} ± {baseline_std:.2f} ms  "
      f"({1000/baseline_mean:.1f} FPS)")

# ── Sweep cell sizes for proposed ─────────────────────────────────────────────
print(f"\n  {'cell_size':>10}  {'grid':>8}  {'ms/frame':>10}  {'±':>6}  "
      f"{'FPS':>7}  {'speedup':>8}  {'cands/boid':>10}")
print("  " + "-" * 66)

records = []
for cs in CELL_SIZES:
    sim_p = SpatialBoids(N_BOIDS, WIDTH, HEIGHT, cell_size=float(cs))
    mean_p, std_p = bench(sim_p)

    cols = int(np.ceil(WIDTH  / cs))
    rows = int(np.ceil(HEIGHT / cs))
    speedup = baseline_mean / mean_p

    # Estimate average candidates per query = boids spread over 3×3-cell window
    cells_total = cols * rows
    cells_per_9 = min(9, cells_total)   # clamp if grid is smaller than 3×3
    avg_cands   = N_BOIDS * cells_per_9 / cells_total

    ratio = cs / PERCEPTION_R

    print(f"  {cs:>10.0f}  {cols}×{rows:>3}  {mean_p:>10.2f}  "
          f"{std_p:>6.2f}  {1000/mean_p:>7.1f}  {speedup:>7.2f}×  {avg_cands:>10.1f}")

    records.append({
        "cell_size":        cs,
        "ratio_to_perc_r":  round(ratio, 3),
        "grid_cols":        cols,
        "grid_rows":        rows,
        "total_cells":      cols * rows,
        "est_cands_per_q":  round(avg_cands, 1),
        "proposed_mean_ms": round(mean_p, 3),
        "proposed_std_ms":  round(std_p,  3),
        "proposed_fps":     round(1000 / mean_p, 1),
        "baseline_mean_ms": round(baseline_mean, 3),
        "baseline_fps":     round(1000 / baseline_mean, 1),
        "speedup":          round(speedup, 3),
    })

df = pd.DataFrame(records)
csv_path = os.path.join(OUT_DIR, "gridsize_runtime.csv")
df.to_csv(csv_path, index=False)
print(f"\n  Saved → {csv_path}")

# ── Plots ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor("#0d0d0d")
fig.suptitle(
    f"Spatial Hash Grid-Size Sweep  ·  n = {N_BOIDS} boids  ·  "
    f"world = {WIDTH}×{HEIGHT}  ·  perception_r = {PERCEPTION_R:.0f}",
    color="white", fontsize=11, y=1.01,
)

for ax in axes:
    ax.set_facecolor("#141414")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.grid(True, alpha=0.2, color="white")

cs_arr      = df["cell_size"].values
mean_arr    = df["proposed_mean_ms"].values
fps_arr     = df["proposed_fps"].values
speedup_arr = df["speedup"].values

# x-axis ticks: show cell size in world units AND as multiples of perception_r
xtick_vals = cs_arr
xtick_labs = [f"{v/PERCEPTION_R:.2g}×\n({int(v)} wu)" for v in cs_arr]

stride = max(1, len(cs_arr) // 7)   # show ~7 ticks regardless of sweep length

# ── Plot 1: ms / frame ────────────────────────────────────────────────────────
ax = axes[0]
ax.axhline(baseline_mean, color="#ff6b6b", lw=1.5, ls="--",
           label=f"Baseline {baseline_mean:.1f} ms")
ax.plot(cs_arr, mean_arr, "s-", color="#6bffd8", lw=2, ms=6, label="Proposed")
ax.fill_between(cs_arr,
                mean_arr - df["proposed_std_ms"].values,
                mean_arr + df["proposed_std_ms"].values,
                color="#6bffd8", alpha=0.15)
ax.set_xlabel("Cell Size  (multiples of perception_r)")
ax.set_ylabel("ms / frame")
ax.set_title("Runtime per Frame vs Cell Size")
ax.set_xscale("log")
ax.set_xticks(xtick_vals[::stride])
ax.set_xticklabels(xtick_labs[::stride], fontsize=7)
ax.legend(facecolor="#1a1a1a", labelcolor="white", edgecolor="#444", fontsize=8)

# Mark optimal cell size = perception_radius
ax.axvline(PERCEPTION_R, color="#fdcb6e", lw=1, ls=":")
ax.text(PERCEPTION_R * 1.05, ax.get_ylim()[1] * 0.95,
        f"optimal\n({PERCEPTION_R:.0f} wu)",
        color="#fdcb6e", fontsize=7, va="top")
ax.axvline(WORLD_SIZE, color="#ff6b6b", lw=1, ls=":")
ax.text(WORLD_SIZE * 0.55, ax.get_ylim()[1] * 0.95, "world-size",
        color="#ff6b6b", fontsize=7, va="top")

# ── Plot 2: FPS ───────────────────────────────────────────────────────────────
ax = axes[1]
ax.axhline(1000 / baseline_mean, color="#ff6b6b", lw=1.5, ls="--",
           label=f"Baseline {1000/baseline_mean:.1f} FPS")
ax.plot(cs_arr, fps_arr, "s-", color="#6bffd8", lw=2, ms=6, label="Proposed")
ax.axhline(60, color="#a29bfe", ls="--", lw=1, label="60 FPS")
ax.axhline(30, color="#fdcb6e", ls="--", lw=1, label="30 FPS")
ax.set_xlabel("Cell Size  (multiples of perception_r)")
ax.set_ylabel("FPS")
ax.set_title("Frames Per Second vs Cell Size")
ax.set_xscale("log")
ax.set_xticks(xtick_vals[::stride])
ax.set_xticklabels(xtick_labs[::stride], fontsize=7)
ax.legend(facecolor="#1a1a1a", labelcolor="white", edgecolor="#444", fontsize=8)

# ── Plot 3: Speedup bar ───────────────────────────────────────────────────────
ax = axes[2]
colors = ["#6bffd8" if s >= 1.0 else "#ff6b6b" for s in speedup_arr]
bars = ax.bar(range(len(cs_arr)), speedup_arr,
              color=colors, alpha=0.85, edgecolor="#0d0d0d")
ax.axhline(1.0, color="white", lw=1, ls="--", alpha=0.5,
           label="Speedup = 1× (break-even)")

for i, (b, v) in enumerate(zip(bars, speedup_arr)):
    if i % stride == 0:
        ax.text(b.get_x() + b.get_width() / 2,
                v + 0.05, f"{v:.1f}×",
                ha="center", color="white", fontsize=7, fontweight="bold")

ax.set_xticks(range(len(cs_arr)))
ax.set_xticklabels([f"{int(v)}" for v in cs_arr],
                   rotation=45, ha="right", fontsize=7)
ax.set_xlabel("Cell Size (world units)")
ax.set_ylabel("Speedup over Baseline (×)")
ax.set_title("Speedup vs Cell Size")
ax.legend(facecolor="#1a1a1a", labelcolor="white", edgecolor="#444", fontsize=8)

plt.tight_layout(pad=2)
plot_path = os.path.join(OUT_DIR, "gridsize_plots.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
print(f"  Saved → {plot_path}")
plt.show()

print("\n  Done! Full table:")
print(df[["cell_size", "ratio_to_perc_r", "grid_cols", "grid_rows",
          "est_cands_per_q", "proposed_mean_ms", "speedup", "proposed_fps"]
         ].to_string(index=False))