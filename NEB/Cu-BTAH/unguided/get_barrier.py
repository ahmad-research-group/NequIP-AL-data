#!/usr/bin/env python3

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline

# -------------------------------------------------------
# Plot styling
# -------------------------------------------------------

SMALL_SIZE = 14
MEDIUM_SIZE = 18

plt.rc('font', size=SMALL_SIZE)
plt.rc('axes', titlesize=SMALL_SIZE)
plt.rc('axes', labelsize=SMALL_SIZE)
plt.rc('xtick', labelsize=SMALL_SIZE)
plt.rc('ytick', labelsize=SMALL_SIZE)
plt.rc('legend', fontsize=SMALL_SIZE)
plt.rc('figure', titlesize=SMALL_SIZE)
plt.rc('axes', labelsize=MEDIUM_SIZE)

#plt.rcParams.update({
#    'font.family': 'Arial'
#})

# -------------------------------------------------------
# User settings
# -------------------------------------------------------

al_pattern = "neb_out_*"

al_filename = "final_image_energies.txt"
mlip_filename = "mlip_energies.txt"
#initial_mlip_filename = "initial_mlip_energies.txt"
dft_file = "dft_energies.txt"

save_name = "neb_energy_comparison"

# -------------------------------------------------------

# Read DFT energies
dft = np.loadtxt(dft_file)
dft_barrier = np.max(dft) - dft[0]

# Read MLIP energies
mlip = np.loadtxt(mlip_filename)
mlip_barrier = np.max(mlip) - mlip[0]

# Read initial MLIP energies
#initial_mlip = np.loadtxt(initial_mlip_filename)
#initial_mlip_barrier = np.max(initial_mlip) - initial_mlip[0]

# Find all active learning iterations
# (only numbered folders, e.g. skip neb_out_initial_mlip)
neb_dirs = sorted(
    [d for d in glob.glob(al_pattern) if d.split("_")[-1].isdigit()],
    key=lambda x: int(x.split("_")[-1])
)

n_iter = len(neb_dirs)

if n_iter == 0:
    raise RuntimeError("No neb_out_* directories found.")

# -------------------------------------------------------
# Spline smoothing
# -------------------------------------------------------

x = np.arange(len(dft))
x_smooth = np.linspace(x.min(), x.max(), 300)

def smooth_curve(x, y):
    spline = make_interp_spline(x, y, k=2)
    return spline(x_smooth)

# -------------------------------------------------------
# Single combined plot
# -------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

# Colors for MLIP-AL_1 ... MLIP-AL_5
colors = ["#0072B2", "#D4621A", "#F0E442", "#009E73", "#C0001A"]
if n_iter > len(colors):
    raise RuntimeError(f"Only {len(colors)} AL colors defined, found {n_iter} iterations.")

al_barriers = {}

for color, folder in zip(colors, neb_dirs):

    # -----------------------------
    # Active learning energies
    # -----------------------------
    al_file = os.path.join(folder, al_filename)

    if not os.path.exists(al_file):
        continue

    al = np.loadtxt(al_file, usecols=1)
    al_barrier = np.max(al) - al[0]

    iter_num = int(folder.split("_")[-1]) + 1
    al_barriers[iter_num] = al_barrier

    images_al = np.arange(len(al))

    ax.plot(
        x_smooth,
        smooth_curve(images_al, al),
        "-",
        lw=2,
        color=color,
        label=rf"MLIP-AL$_{{{iter_num}}}$"
    )
    ax.plot(
        images_al,
        al,
        "o",
        ms=5,
        color=color,
    )


# -----------------------------
# Plot initial MLIP (dashed)
# -----------------------------
#images_initial_mlip = np.arange(len(initial_mlip))

#ax.plot(
#    x_smooth,
#    smooth_curve(images_initial_mlip, initial_mlip),
#    "--",
#    lw=2,
#    color="#AA90B2",
#    label="MLIP-Initial"
#)
#ax.plot(
#    images_initial_mlip,
#    initial_mlip,
#    "o",
#    ms=5,
#    color="#AA90B2",
#)


# -----------------------------
# Plot MLIP (dashed)
# -----------------------------
images_mlip = np.arange(len(mlip))

ax.plot(
    x_smooth,
    smooth_curve(images_mlip, mlip),
    "--",
    lw=2,
    color="#7F7F7F",
    label="MLIP-AIMD"
)
ax.plot(
    images_mlip,
    mlip,
    "o",
    ms=5,
    color="#7F7F7F",
)



# -----------------------------
# Plot DFT (dashed)
# -----------------------------
dft_images = np.arange(len(dft))

ax.plot(
    x_smooth,
    smooth_curve(dft_images, dft),
    "--",
    lw=2,
    color="#000000",
    label="DFT"
)
ax.plot(
    dft_images,
    dft,
    "o",
    ms=5,
    color="#000000",
)


ax.set_xlabel("Reaction coordinate")
ax.set_ylabel("Energy (eV)")
ax.grid(alpha=0.3)


# -----------------------------
# Shared box style (barrier box + legend)
# -----------------------------
box_style = dict(
    facecolor="white",
    edgecolor="black",
    alpha=0.9,
    boxstyle="square,pad=0.5",
)


# -----------------------------
# Barrier text box (outside plot, top)
# -----------------------------
al_lines = [
    rf"$\Delta E_{{MLIP\text{{-}}AL_{{{iter_num}}}}}$: {barrier:.3f} eV"
    for iter_num, barrier in al_barriers.items()
]
extra_lines = [
    rf"$\Delta E_{{MLIP\text{{-}}AIMD}}$: {mlip_barrier:.3f} eV",
    rf"$\Delta E_{{DFT}}$: {dft_barrier:.3f} eV",
]
text = "\n".join(al_lines + extra_lines)

barrier_box = ax.text(
    1.07,
    0.85,
    text,
    transform=ax.transAxes,
    va="top",
    ha="left",
    fontsize=SMALL_SIZE,
    bbox=box_style,
)


# -----------------------------
# Legend (outside plot, single column, stacked below the barrier box)
# -----------------------------

# Render once so we can measure the barrier box and place the legend
# directly beneath it with no overlap, regardless of its size.
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
bbox_disp = barrier_box.get_window_extent(renderer)
bbox_axes = ax.transAxes.inverted().transform(bbox_disp)
legend_top_y = bbox_axes[0][1] - 0.04  # small gap below the barrier box

leg = ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.02, legend_top_y),
    ncol=1,
    frameon=True,
    fontsize=SMALL_SIZE,
    borderaxespad=0,
    fancybox=False,
)
leg.get_frame().set_facecolor(box_style["facecolor"])
leg.get_frame().set_edgecolor(box_style["edgecolor"])
leg.get_frame().set_alpha(box_style["alpha"])


plt.tight_layout()


plt.savefig(save_name + ".png", dpi=300, bbox_inches="tight")
plt.savefig(save_name + ".pdf", bbox_inches="tight")
plt.grid(False)

plt.show()
