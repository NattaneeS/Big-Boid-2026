"""
animate_results.py — Save side-by-side animation as GIF / MP4
Usage: python visualization/animate_results.py --n 300 --frames 120 --out demo/boids.gif
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from algorithms.baseline import NaiveBoids
from algorithms.proposed import SpatialBoids

WIDTH, HEIGHT = 600, 500


def run(n: int, frames: int, output: str):
    sim_b = NaiveBoids(n, WIDTH, HEIGHT)
    sim_p = SpatialBoids(n, WIDTH, HEIGHT)

    fig, (ax_b, ax_p) = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0d0d0d")
    fig.suptitle("Boids: Baseline O(n²)  vs  Proposed O(n) Spatial Hash",
                 color="white", fontsize=12, fontweight="bold")

    for ax, title, col in [
        (ax_b, "Baseline  — Forward Euler", "#ff6b6b"),
        (ax_p, "Proposed — Symplectic Euler + Spatial Hash", "#6bffd8"),
    ]:
        ax.set_facecolor("#0d0d0d")
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, HEIGHT)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, color=col, fontsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor(col); spine.set_linewidth(1.5)

    pb, vb = sim_b.get_state()
    pp, vp = sim_p.get_state()
    qb = ax_b.quiver(pb[:, 0], pb[:, 1], vb[:, 0], vb[:, 1],
                     color="#ff6b6b", alpha=0.9, scale=80, width=0.004)
    qp = ax_p.quiver(pp[:, 0], pp[:, 1], vp[:, 0], vp[:, 1],
                     color="#6bffd8", alpha=0.9, scale=80, width=0.004)
    tb = ax_b.text(4, HEIGHT - 14, "", color="white", fontsize=8, family="monospace")
    tp = ax_p.text(4, HEIGHT - 14, "", color="white", fontsize=8, family="monospace")

    def update(_):
        t_b = sim_b.step()
        t_p = sim_p.step()
        pb2, vb2 = sim_b.get_state()
        pp2, vp2 = sim_p.get_state()
        qb.set_offsets(pb2); qb.set_UVC(vb2[:, 0], vb2[:, 1])
        qp.set_offsets(pp2); qp.set_UVC(vp2[:, 0], vp2[:, 1])
        tb.set_text(f"{t_b:.1f} ms ({1000/t_b:.0f} FPS)" if t_b else "")
        tp.set_text(f"{t_p:.1f} ms ({1000/t_p:.0f} FPS)" if t_p else "")
        return qb, qp, tb, tp

    ani = animation.FuncAnimation(fig, update, frames=frames, blit=False)

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    ext = os.path.splitext(output)[1].lower()
    if ext == ".gif":
        writer = animation.PillowWriter(fps=20)
    else:
        writer = animation.FFMpegWriter(fps=30, bitrate=1800)

    print(f"Saving {frames} frames → {output} ...")
    ani.save(output, writer=writer, dpi=120)
    print("Done!")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--out", type=str, default="demo/boids_comparison.gif")
    args = parser.parse_args()
    run(args.n, args.frames, args.out)
