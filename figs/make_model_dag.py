"""Render the generative graphical model (plate diagram) of the hierarchical
whole-heart EP emulator (``hierarchical_ep_model_vi``).

Dependency-free (matplotlib only) so the figure is stable, regenerable, and
embeddable in the demo notebook and the paper. Outputs ``figs/model_dag.png``.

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
TITLE = "#141a22"


def caption(ax, x, y, text, fontsize=9.2):
    """Small grey annotation above/below a node."""
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, color=LABEL_GRAY, linespacing=1.3)


def lat_var(ax, x, y, symbol, r=0.45, face="white", fontsize=15):
    ax.add_patch(Circle((x, y), r, facecolor=face,
                        edgecolor=NODE_EDGE, linewidth=1.6))
    ax.text(x, y, symbol, ha="center", va="center", fontsize=fontsize)


def covariate(ax, x, y, symbol, half=0.5, fontsize=15):
    ax.add_patch(FancyBboxPatch(
        (x - half, y - half), 2 * half, 2 * half,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=GOLD_FILL, edgecolor=GOLD_EDGE, linewidth=1.6))
    ax.text(x, y, symbol, ha="center", va="center", fontsize=fontsize)


def arrow(ax, p0, p1, r0=0.0, r1=0.0, text=None, lw=1.5):
    """Arrow from p0 to p1, trimmed by radii r0/r1 at each end."""
    (x0, y0), (x1, y1) = p0, p1
    ang = atan2(y1 - y0, x1 - x0)
    xs, ys = x0 + r0 * cos(ang), y0 + r0 * sin(ang)
    xe, ye = x1 - r1 * cos(ang), y1 - r1 * sin(ang)
    ax.add_patch(FancyArrowPatch((xs, ys), (xe, ye), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=lw, color=NAVY,
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text((xs + xe) / 2, (ys + ye) / 2 + 0.18, text, ha="center",
                va="center", fontsize=9, style="italic", color=LABEL_GRAY)


def main():
    fig, ax = plt.subplots(figsize=(13.5, 10.4))
    ax.set_xlim(0, 14.3)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    ax.text(7.15, 10.05,
            "Cardiac Digital Twin \u2014 Hierarchical Whole-Heart EP Emulator: "
            r"Generative Graphical Model (Chamber $c \in \{A, V\}$)",
            ha="center", va="center", fontsize=14, fontweight="bold", color=TITLE)

    # ---- rotated row labels ----
    for y, t in ((8.2, "Population"), (6.05, "Patient"), (3.75, "Simulation")):
        ax.text(0.3, y, t, rotation=90, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=LABEL_GRAY)

    # ---- population level ----
    pop = (
        (1.7, r"$\mu_{\alpha,c}$", "Global\nbaseline"),
        (3.6, r"$\tau_{\alpha,c}$", "Baseline\npatient SD"),
        (6.1, r"$\mathbf{w}_c$", "SSM shape weights\n(Student-t)"),
        (9.6, r"$\mu_{\beta,c}$", "Global EP\nresponse"),
        (11.5, r"$\tau_{\beta,c}$", "EP response\npatient SD"),
    )
    for x, sym, cap in pop:
        caption(ax, x, 9.15, cap)
        lat_var(ax, x, 8.2, sym)

    # ---- patients plate ----
    ax.add_patch(FancyBboxPatch(
        (0.95, 2.25), 11.55, 5.35,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor=PLATE_FILL, edgecolor=NAVY, linewidth=1.7))
    ax.text(12.25, 2.5, r"Patients   $j = 1, ..., J$", ha="right", va="center",
            fontsize=10, fontweight="bold", color=NAVY)

    # ---- patient level ----
    A, M, B = (2.6, 6.05), (6.15, 6.05), (10.5, 6.05)
    lat_var(ax, *A, r"$\alpha_{j,c}$", r=0.55)
    caption(ax, A[0], 5.05, "Patient\nbaseline")
    covariate(ax, *M, r"$\mathbf{m}_j$")
    caption(ax, M[0], 5.05, "SSM shape modes\n(K = 3)")
    lat_var(ax, *B, r"$\beta_{j,c}$", r=0.55)
    caption(ax, B[0], 5.05, "Patient EP coefs\n(M = 9)")

    # ---- simulations plate (dashed, nested inside patients plate) ----
    ax.add_patch(FancyBboxPatch(
        (1.35, 2.6), 9.55, 2.1,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="none", edgecolor=NAVY, linewidth=1.4, linestyle="--"))
    ax.text(10.6, 2.85, r"Simulations   $i = 1, ..., N_j$", ha="right",
            va="center", fontsize=10, fontweight="bold", color=NAVY)

    PHI, Y = (2.7, 3.75), (6.4, 3.75)
    covariate(ax, *PHI, r"$\phi_{ij,c}$")
    caption(ax, PHI[0], 2.98, "Reciprocal EP\npoly features")
    lat_var(ax, *Y, r"$y_{ij,c}$", r=0.5, face=Y_FILL)
    caption(ax, Y[0], 2.98, "Observed TAT")

    # ---- observation noise (outside the patients plate) ----
    S = (13.4, 3.75)
    caption(ax, S[0], 4.55, "Obs. noise\nSD")
    lat_var(ax, *S, r"$\sigma_c$", r=0.45)

    # ---- arrows ----
    arrow(ax, (1.7, 8.2), A, r0=0.45, r1=0.58)     # mu_alpha -> alpha
    arrow(ax, (3.6, 8.2), A, r0=0.45, r1=0.58)     # tau_alpha -> alpha
    arrow(ax, (6.1, 8.2), A, r0=0.45, r1=0.58)     # w_c -> alpha
    arrow(ax, (6.1, 8.2), B, r0=0.45, r1=0.58)     # w_c -> beta
    arrow(ax, (9.6, 8.2), B, r0=0.45, r1=0.58)     # mu_beta -> beta
    arrow(ax, (11.5, 8.2), B, r0=0.45, r1=0.58)    # tau_beta -> beta
    arrow(ax, M, A, r0=0.55, r1=0.58, text="baseline")   # m_j -> alpha
    arrow(ax, M, B, r0=0.55, r1=0.58, text="1/CV term")  # m_j -> beta
    arrow(ax, A, Y, r0=0.58, r1=0.53)              # alpha -> y
    arrow(ax, B, Y, r0=0.58, r1=0.53)              # beta -> y
    arrow(ax, PHI, Y, r0=0.53, r1=0.53)            # phi -> y
    arrow(ax, S, Y, r0=0.48, r1=0.53)              # sigma_c -> y

    # ---- legend ----
    ly = 1.35
    lat_var(ax, 1.5, ly, "", r=0.3)
    ax.text(2.05, ly, "Latent random variable", va="center", fontsize=10)
    lat_var(ax, 4.9, ly, "", r=0.3, face=Y_FILL)
    ax.text(5.45, ly, "Observed TAT output", va="center", fontsize=10)
    covariate(ax, 8.7, ly, "", half=0.3)
    ax.text(9.25, ly, "Fixed observed covariate", va="center", fontsize=10)

    out = Path(__file__).resolve().parent / "model_dag.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()