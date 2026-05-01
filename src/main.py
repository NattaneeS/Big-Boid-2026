"""
main.py — Interactive Boids Demo
Runs both Baseline and Proposed side-by-side using matplotlib animation.

Controls:
  +/- buttons      : add / remove 100 boids
  Grid Size slider : change the spatial-hash cell size in the Proposed sim.
                     Left  = cell_size == perception_radius (optimal, ~O(n))
                     Right = cell_size == world size        (one giant cell, ~O(n²))
  Separation / Alignment / Cohesion sliders: tune boid behaviour
  Q                : quit
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from algorithms.baseline import NaiveBoids
from algorithms.proposed import SpatialBoids

WIDTH, HEIGHT = 600, 500
N_INIT = 200

PERCEPTION_RADIUS = 60.0
WORLD_SIZE = max(WIDTH, HEIGHT)


def make_sims(n, cell_size=PERCEPTION_RADIUS):
    return NaiveBoids(n, WIDTH, HEIGHT), SpatialBoids(n, WIDTH, HEIGHT,
                                                       cell_size=cell_size)


# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 8), facecolor="#0d0d0d")
fig.suptitle("Boids Simulation — Baseline vs Proposed", color="white",
             fontsize=14, fontweight="bold", y=0.99)

ax_b = fig.add_axes([0.02, 0.22, 0.44, 0.72])
ax_p = fig.add_axes([0.54, 0.22, 0.44, 0.72])

for ax, title, color in [
    (ax_b, "Baseline  O(n²) · Forward Euler", "#ff6b6b"),
    (ax_p, "Proposed  O(n) · Spatial Hash + Symplectic Euler", "#6bffd8"),
]:
    ax.set_facecolor("#0d0d0d")
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(1.5)
    ax.set_title(title, color=color, fontsize=10, pad=4)

sim_b, sim_p = make_sims(N_INIT)
state = {"n": N_INIT, "sim_b": sim_b, "sim_p": sim_p}

pos_b, vel_b = sim_b.get_state()
pos_p, vel_p = sim_p.get_state()
quiv_b = ax_b.quiver(pos_b[:, 0], pos_b[:, 1],
                     vel_b[:, 0], vel_b[:, 1],
                     color="#ff6b6b", alpha=0.85, scale=80, width=0.004)
quiv_p = ax_p.quiver(pos_p[:, 0], pos_p[:, 1],
                     vel_p[:, 0], vel_p[:, 1],
                     color="#6bffd8", alpha=0.85, scale=80, width=0.004)

fps_b_text = ax_b.text(4, HEIGHT - 14, "", color="white", fontsize=9, family="monospace")
fps_p_text = ax_p.text(4, HEIGHT - 14, "", color="white", fontsize=9, family="monospace")

# Grid-size annotation shown inside proposed panel
grid_ann = ax_p.text(4, 14, "", color="#fdcb6e", fontsize=8, family="monospace")

n_text = fig.text(0.5, 0.95, f"Boids: {state['n']}", ha="center",
                  color="white", fontsize=11, family="monospace")

# ── Behaviour sliders (left column) ───────────────────────────────────────────
ax_sep = fig.add_axes([0.06, 0.145, 0.35, 0.022])
ax_ali = fig.add_axes([0.06, 0.110, 0.35, 0.022])
ax_coh = fig.add_axes([0.06, 0.075, 0.35, 0.022])

sl_sep = Slider(ax_sep, 'Separation', 0.0, 3.0, valinit=1.5, color="#ff9f43")
sl_ali = Slider(ax_ali, 'Alignment ', 0.0, 3.0, valinit=1.0, color="#48dbfb")
sl_coh = Slider(ax_coh, 'Cohesion  ', 0.0, 3.0, valinit=1.0, color="#ff6b81")

# ── Grid-size slider (right column) ───────────────────────────────────────────
#   value range: PERCEPTION_RADIUS  →  WORLD_SIZE
#   left  = cell ≈ one boid's perception (optimal)
#   right = cell = whole world (degenerates to naive scan)
ax_gs = fig.add_axes([0.54, 0.110, 0.42, 0.022])
sl_gs = Slider(
    ax_gs,
    'Grid Cell',
    PERCEPTION_RADIUS,
    float(WORLD_SIZE),
    valinit=PERCEPTION_RADIUS,
    color="#a29bfe",
)
sl_gs.label.set_color("white")
sl_gs.valtext.set_color("white")
sl_gs.ax.set_facecolor("#1a1a2e")

# Label endpoints
ax_gs.text(0.0, -1.6, f"optimal\n({PERCEPTION_RADIUS:.0f})",
           transform=ax_gs.transAxes, color="#6bffd8", fontsize=7, ha="left")
ax_gs.text(1.0, -1.6, f"world-size\n({WORLD_SIZE:.0f})",
           transform=ax_gs.transAxes, color="#ff6b6b", fontsize=7, ha="right")

for sl in (sl_sep, sl_ali, sl_coh):
    sl.label.set_color("white")
    sl.valtext.set_color("white")
    sl.ax.set_facecolor("#1a1a2e")

# ── +/- boid buttons ──────────────────────────────────────────────────────────
ax_btn_add = fig.add_axes([0.58, 0.03, 0.10, 0.05])
ax_btn_rem = fig.add_axes([0.70, 0.03, 0.10, 0.05])
btn_add = Button(ax_btn_add, "+100 Boids", color="#2d3436", hovercolor="#636e72")
btn_rem = Button(ax_btn_rem, "−100 Boids", color="#2d3436", hovercolor="#636e72")
btn_add.label.set_color("white")
btn_rem.label.set_color("white")

# ── Cell-count indicator label ─────────────────────────────────────────────────
ax_gs_info = fig.add_axes([0.54, 0.060, 0.42, 0.022])
ax_gs_info.axis("off")
gs_info_text = ax_gs_info.text(
    0.5, 0.5, "", ha="center", va="center",
    color="#fdcb6e", fontsize=8, family="monospace",
    transform=ax_gs_info.transAxes,
)


def _cell_info_str(cell_size: float) -> str:
    cols = int(np.ceil(WIDTH  / cell_size))
    rows = int(np.ceil(HEIGHT / cell_size))
    ratio = cell_size / PERCEPTION_RADIUS
    return (f"cell={cell_size:.0f} wu  →  {cols}×{rows} grid  "
            f"({ratio:.1f}× perception radius)")


def _update_grid_info():
    cs = state["sim_p"].cell_size
    gs_info_text.set_text(_cell_info_str(cs))
    grid_ann.set_text(
        f"cell={cs:.0f}  grid={int(np.ceil(WIDTH/cs))}×{int(np.ceil(HEIGHT/cs))}"
    )


_update_grid_info()


# ── Helpers ───────────────────────────────────────────────────────────────────
def _apply_weights():
    for sim in (state["sim_b"], state["sim_p"]):
        sim.w_separation = sl_sep.val
        sim.w_alignment  = sl_ali.val
        sim.w_cohesion   = sl_coh.val


def rebuild(n, cell_size=None):
    state["n"] = max(50, n)
    if cell_size is None:
        cell_size = sl_gs.val

    ani.event_source.stop()

    state["sim_b"], state["sim_p"] = make_sims(state["n"], cell_size=cell_size)
    _apply_weights()
    n_text.set_text(f"Boids: {state['n']}")
    _update_grid_info()

    pb, vb = state["sim_b"].get_state()
    pp, vp = state["sim_p"].get_state()

    global quiv_b, quiv_p
    quiv_b.remove()
    quiv_p.remove()

    quiv_b = ax_b.quiver(pb[:, 0], pb[:, 1], vb[:, 0], vb[:, 1],
                         color="#ff6b6b", alpha=0.85, scale=80, width=0.004)
    quiv_p = ax_p.quiver(pp[:, 0], pp[:, 1], vp[:, 0], vp[:, 1],
                         color="#6bffd8", alpha=0.85, scale=80, width=0.004)

    ani.event_source.start()


# ── Slider / button callbacks ─────────────────────────────────────────────────
def on_behaviour_slider(_):
    _apply_weights()


def on_grid_slider(val):
    """Hot-swap the grid cell size without restarting the simulation."""
    state["sim_p"].set_cell_size(float(val))
    _update_grid_info()


sl_sep.on_changed(on_behaviour_slider)
sl_ali.on_changed(on_behaviour_slider)
sl_coh.on_changed(on_behaviour_slider)
sl_gs.on_changed(on_grid_slider)

btn_add.on_clicked(lambda _: rebuild(state["n"] + 100))
btn_rem.on_clicked(lambda _: rebuild(state["n"] - 100))


# ── Animation loop ────────────────────────────────────────────────────────────
def animate(_frame):
    sb, sp = state["sim_b"], state["sim_p"]
    t_b = sb.step()
    t_p = sp.step()

    pb, vb = sb.get_state()
    pp, vp = sp.get_state()

    quiv_b.set_offsets(pb)
    quiv_b.set_UVC(vb[:, 0], vb[:, 1])
    quiv_p.set_offsets(pp)
    quiv_p.set_UVC(vp[:, 0], vp[:, 1])

    fps_b = 1000 / t_b if t_b > 0 else 0
    fps_p = 1000 / t_p if t_p > 0 else 0
    fps_b_text.set_text(f"{t_b:.1f} ms/frame  ({fps_b:.0f} FPS)")
    fps_p_text.set_text(f"{t_p:.1f} ms/frame  ({fps_p:.0f} FPS)")

    return quiv_b, quiv_p, fps_b_text, fps_p_text, grid_ann


ani = animation.FuncAnimation(fig, animate, interval=30, blit=False,
                               cache_frame_data=False)
plt.show()