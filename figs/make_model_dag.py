"""Render the generative graphical model (plate diagram) of the hierarchical
whole-heart EP emulator (``hierarchical_ep_model_vi``).

Dependency-free (matplotlib only) so the figure is stable, regenerable, and
embeddable in the demo notebook and the paper. Outputs ``figs/model_dag.png``
(placed alongside this script).

Run from the repo root:  python figs/make_model_dag.py
"""
from math import atan2, cos, sin
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

NAVY = "#22405f"          # plate edge / arrows
PLATE_FILL = "#eef3fa"    # patients plate fill
GOLD_FILL = "#faf3e2"     # observed covariate fill
GOLD_EDGE = "#b9892e"     # observed covariate edge
NODE_EDGE = "#2f3b4a"     # latent / observed node edge
Y_FILL = "#c8d3e0"        # observed TAT node fill
LABEL_GRAY = "#66707d"


def caption(ax, x, y, text, fontsize=9.0, ha="center"):
    """Small grey annotation above/below a node."""
    ax.text(x, y, text, ha=ha, va="center",
            fontsize=fontsize, color=LABEL_GRAY, linespacing=1.25, zorder=5)


def lat_var(ax, x, y, symbol, r=0.46, face="white", fontsize=13):
    ax.add_patch(Circle((x, y), r, facecolor=face,
                        edgecolor=NODE_EDGE, linewidth=1.6, zorder=4))
    ax.text(x, y, symbol, ha="center", va="center", fontsize=fontsize, zorder=5)


def covariate(ax, x, y, symbol, half_w=0.48, half_h=0.48, fontsize=13.5):
    ax.add_patch(FancyBboxPatch(
        (x - half_w, y - half_h), 2 * half_w, 2 * half_h,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=GOLD_FILL, edgecolor=GOLD_EDGE, linewidth=1.6, zorder=4))
    ax.text(x, y, symbol, ha="center", va="center", fontsize=fontsize, zorder=5)


def arrow(ax, p0, p1, r0=0.0, r1=0.0, text=None, lw=1.5, text_dy=0.22):
    """Arrow from p0 to p1, trimmed by radii r0/r1 at each end."""
    (x0, y0), (x1, y1) = p0, p1
    ang = atan2(y1 - y0, x1 - x0)
    xs, ys = x0 + r0 * cos(ang), y0 + r0 * sin(ang)
    xe, ye = x1 - r1 * cos(ang), y1 - r1 * sin(ang)
    ax.add_patch(FancyArrowPatch((xs, ys), (xe, ye), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=lw, color=NAVY,
                                 shrinkA=0, shrinkB=0, zorder=3))
    if text:
        ax.text((xs + xe) / 2, (ys + ye) / 2 + text_dy, text, ha="center",
                va="center", fontsize=8.8, style="italic", color=LABEL_GRAY,
                zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(15.5, 8.9))
    ax.set_xlim(0, 16.6)
    ax.set_ylim(0.10, 9.65)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- rotated row labels ----
    for y, t in ((8.85, "Population"), (5.75, "Patient"), (3.30, "Observation")):
        ax.text(0.35, y, t, rotation=90, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=LABEL_GRAY)

    # ---- patients plate ----
    ax.add_patch(FancyBboxPatch(
        (0.95, 1.80), 13.85, 5.15,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=PLATE_FILL, edgecolor=NAVY, linewidth=1.7, zorder=1))
    ax.text(14.55, 2.04, r"Patients   $j = 1, \dots, J$   ($J = 19$)",
            ha="right", va="center", fontsize=10, fontweight="bold",
            color=NAVY, zorder=5)

    # ---- observations plate (dashed, nested inside patients plate) ----
    ax.add_patch(FancyBboxPatch(
        (1.40, 2.25), 10.20, 1.90,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="none", edgecolor=NAVY, linewidth=1.4, linestyle="--",
        zorder=2))
    ax.text(11.35, 2.48, r"Observations   $n = 1, \dots, N_j$", ha="right",
            va="center", fontsize=9.8, fontweight="bold", color=NAVY, zorder=5)

    # ---- higher-order coefficient plate (p = 2, ..., P) ----
    ax.add_patch(FancyBboxPatch(
        (10.85, 4.40), 3.70, 4.95,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="none", edgecolor=NAVY, linewidth=1.35, linestyle="--",
        zorder=2))
    ax.text(14.35, 4.58, r"$p = 2, \dots, P$", ha="right",
            va="center", fontsize=9.3, fontweight="bold", color=NAVY, zorder=5)

    # ---- population level ----
    MU_A, TAU_A = (1.55, 8.05), (3.00, 8.05)
    W_A, W_B = (4.85, 8.05), (6.75, 8.05)
    MU_B1, TAU_B1 = (8.60, 8.05), (10.05, 8.05)
    MU_BP, TAU_BP = (11.85, 8.05), (13.55, 8.05)

    pop_captioned = (
        (MU_A, r"$\mu_\alpha$", "Global\nbaseline"),
        (TAU_A, r"$\tau_\alpha$", "Baseline\npatient SD"),
        (MU_B1, r"$\mu_{\beta,1}$", "Global\n" r"$1/\mathrm{CV}$ slope"),
        (TAU_B1, r"$\tau_{\beta,1}$", r"$1/\mathrm{CV}$ slope" "\npatient SD"),
        (MU_BP, r"$\mu_{\beta,p}$", "Global EP\ncoefs"),
        (TAU_BP, r"$\tau_{\beta,p}$", "EP coefs\npatient SD"),
    )
    for (x, y), sym, cap in pop_captioned:
        caption(ax, x, 8.88, cap, fontsize=8.8)
        lat_var(ax, x, y, sym, r=0.46, fontsize=12.5)

    lat_var(ax, *W_A, r"$w_{\alpha,m}$", r=0.46, fontsize=11.5)
    lat_var(ax, *W_B, r"$w_{\beta_1,m}$", r=0.46, fontsize=11.0)
    caption(ax, 5.80, 8.05, "SSM shape\nweights", fontsize=8.0)
    caption(ax, 5.80, 9.05, r"Shape modes   $m = 1, \dots, M$", fontsize=9.3)

    # ---- patient level ----
    A, S_MODE = (2.75, 5.75), (5.80, 5.75)
    B1, BP = (8.70, 5.75), (12.70, 5.75)

    lat_var(ax, *A, r"$\alpha_j$", r=0.54, fontsize=14)
    caption(ax, A[0], 4.82, "Patient\nbaseline", fontsize=8.8)

    covariate(ax, *S_MODE, r"$\mathbf{s}_j$", half_w=0.48, half_h=0.48,
              fontsize=14)
    caption(ax, S_MODE[0], 4.85, "SSM coordinates\n($M = 3$)", fontsize=8.8)

    lat_var(ax, *B1, r"$\beta_{j,1}$", r=0.54, fontsize=13.5)
    caption(ax, 9.45, 4.82, r"Leading $1/\mathrm{CV}$" "\nslope", fontsize=8.6)

    lat_var(ax, *BP, r"$\beta_{j,p}$", r=0.54, fontsize=13.5)
    caption(ax, 13.05, 4.92, "Higher-order\nEP coefs", fontsize=8.6)

    # ---- observation level ----
    PHI, Y = (3.20, 3.30), (7.80, 3.30)
    covariate(ax, *PHI, r"$\boldsymbol{\phi}(\mathbf{c}_{j,n})$",
              half_w=0.78, half_h=0.44, fontsize=11.5)
    caption(ax, PHI[0], 2.56, "2nd-deg. EP poly\nfeatures ($P = 9$)", fontsize=8.4)

    lat_var(ax, *Y, r"$y_{j,n}$", r=0.52, face=Y_FILL, fontsize=13.5)
    caption(ax, Y[0], 2.54, "Observed TAT", fontsize=8.8)

    # ---- observation noise (outside the patients plate) ----
    SIG = (15.70, 3.30)
    caption(ax, SIG[0], 4.12, "Obs. noise\nSD", fontsize=8.8)
    lat_var(ax, *SIG, r"$\sigma_{\mathrm{obs}}$", r=0.48, fontsize=12.0)

    # ---- arrows ----
    arrow(ax, MU_A, A, r0=0.48, r1=0.56)             # mu_alpha -> alpha_j
    arrow(ax, TAU_A, A, r0=0.48, r1=0.56)            # tau_alpha -> alpha_j
    arrow(ax, W_A, A, r0=0.48, r1=0.56)              # w_alpha,m -> alpha_j

    arrow(ax, W_B, B1, r0=0.48, r1=0.56)             # w_beta1,m -> beta_j,1
    arrow(ax, MU_B1, B1, r0=0.48, r1=0.56)           # mu_beta,1 -> beta_j,1
    arrow(ax, TAU_B1, B1, r0=0.48, r1=0.56)          # tau_beta,1 -> beta_j,1

    arrow(ax, MU_BP, BP, r0=0.48, r1=0.56)           # mu_beta,p -> beta_j,p
    arrow(ax, TAU_BP, BP, r0=0.48, r1=0.56)          # tau_beta,p -> beta_j,p

    arrow(ax, S_MODE, A, r0=0.52, r1=0.56, text="baseline")         # s_j -> alpha_j
    arrow(ax, S_MODE, B1, r0=0.52, r1=0.56, text=r"$1/\mathrm{CV}$ term")  # s_j -> beta_j,1

    arrow(ax, A, Y, r0=0.56, r1=0.54)                # alpha_j -> y_j,n
    arrow(ax, B1, Y, r0=0.56, r1=0.54)               # beta_j,1 -> y_j,n
    arrow(ax, BP, Y, r0=0.56, r1=0.54)               # beta_j,p -> y_j,n
    arrow(ax, (PHI[0] + 0.80, PHI[1]), Y, r0=0.02, r1=0.54)  # phi(c_j,n) -> y_j,n
    arrow(ax, SIG, Y, r0=0.50, r1=0.54)              # sigma_obs -> y_j,n

    # ---- per-chamber footnote ----
    ax.text(8.3, 0.42,
            "All parameters are chamber-specific: the model is fitted "
            "independently for the atria and ventricles.",
            ha="center", va="center", fontsize=10, style="italic",
            color=LABEL_GRAY, zorder=5)

    # ---- legend ----
    ly = 1.05
    lat_var(ax, 2.8, ly, "", r=0.30)
    ax.text(3.35, ly, "Latent random variable", va="center", fontsize=10)
    lat_var(ax, 6.9, ly, "", r=0.30, face=Y_FILL)
    ax.text(7.45, ly, "Observations", va="center", fontsize=10)
    covariate(ax, 10.9, ly, "", half_w=0.30, half_h=0.30)
    ax.text(11.45, ly, "Input features", va="center", fontsize=10)

    out = Path(__file__).resolve().parent / "model_dag.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()