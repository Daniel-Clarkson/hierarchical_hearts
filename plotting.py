"""Figure plotting for hierarchical-hearts VI experiments.

Side-effect-free library split: this module owns everything matplotlib -- no
jax/numpyro/model code here, so figures can be regenerated without importing
the fitting stack (`hierarchical_vi.py`), and the CLI stays a thin driver
(`vi_experiments.py`).

Public helpers
--------------
plot_oos_curves
    Zero-shot-style LOPO R^2 vs. source training points for A_TAT/V_TAT. `curves`
    maps {legend_label: {"train_points", "A_mean", "A_std", "V_mean", "V_std"}};
    overlay the GP Discrepancy Emulator benchmark by passing it inside that
    mapping, e.g. ``{**curves, "GP Discrepancy Emulator": GP_DISCREPANCY_EMULATOR}``.
plot_few_shot_adaptation_curves
    Few-shot-style learning curves (R^2 vs. target training points) with ±1 SD
    bands, overlaid with the hardcoded GP Discrepancy Emulator reference curve.
plot_test_diagnostics
    2x2 held-out test diagnostics (observed vs predicted + residual calibration),
    consuming the {"atria": ..., "ventricles": ...} metrics dict returned by
    `hierarchical_vi.evaluate_test_fit`.
plot_reliability_curve
    Empirical coverage vs. nominal credibility level for A_TAT/V_TAT, from a
    LOPO calibration pickle (``lopo_calibration_N*.pkl``) or its raw dict.
plot_patient_mean_error_caterpillars
    Caterpillar plot of standardized patient-mean errors with 90%/95% bands.
plot_ssm_shape_weights
    Posterior shape-modulation weights (mean, 50% & 90% CI) per SSM mode.
plot_variance_decomposition
    Sequential variance decomposition (EP physics / SSM modes / patient effects /
    residual noise) for A_TAT and V_TAT.
plot_outlier_adaptation
    Observed-vs-predicted grids for few-shot adaptation of an outlier patient,
    consuming the dict produced by `hierarchical_vi.run_outlier_adaptation`.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot_oos_curves(
    curves: dict,
    style: str = "errorbar",  # "errorbar" (matches the zero-shot figure) or "band" (shaded ±1 SD)
    ylim: tuple = None,
    save_path: str = "zero_shot_lopo_comparison.png",
    dpi: int = 300,
):
    """
    Plots zero-shot-style LOPO R^2 vs. total training points for A_TAT and V_TAT.
    `curves` maps {legend_label: {"train_points", "A_mean", "A_std", "V_mean", "V_std"}}.

    Returns
    -------
    fig, axes : matplotlib.figure.Figure, np.ndarray
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
    palette = ["#e377c2", "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    markers = ["o", "s", "^", "D", "v"]

    panels = [
        (axes[0], "A_mean", "A_std", "(a) $A_{TAT}$"),
        (axes[1], "V_mean", "V_std", "(b) $V_{TAT}$"),
    ]

    for ax, m_key, s_key, title in panels:
        for idx, (label, res) in enumerate(curves.items()):
            color = palette[idx % len(palette)]
            marker = markers[idx % len(markers)]
            x = np.asarray(res["train_points"])
            mean = np.asarray(res[m_key])
            std = np.asarray(res[s_key])

            if style == "errorbar":
                ax.errorbar(
                    x,
                    mean,
                    yerr=std,
                    color=color,
                    marker=marker,
                    linewidth=1.8,
                    markersize=5.5,
                    capsize=3.5,
                    label=label,
                )
            else:
                ax.plot(x, mean, color=color, marker=marker, linewidth=1.8, markersize=5.5, label=label)
                ax.fill_between(x, mean - std, np.minimum(mean + std, 1.0), color=color, alpha=0.2)

        ax.set_xlabel("Source training points", fontsize=11)
        ax.set_ylabel("$R^2$", fontsize=11)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.set_title(title, y=-0.26, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", frameon=True, fontsize=9)

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig, axes


# Benchmark reference curves from Lanyon et al., "Weaving the digital tapestry:
# methods for emulating cohorts of cardiac digital twins using Gaussian processes,"
# Annals of Biomedical Engineering 54(2):514-530 (2026). Hardcoded GP
# Discrepancy Emulator ensemble, overlaid on the zero-shot figure in the
# committed results.
GP_DISCREPANCY_EMULATOR = {
    "train_points": np.array([180, 270, 360, 450, 540, 630, 720]),
    "A_mean": np.array([0.491, 0.48, 0.48, 0.465, 0.43, 0.275, 0.4]),
    "A_std": np.array([0.75, 0.9, 0.9, 1.0, 1.2, 1.8, 1.0]),
    "V_mean": np.array([0.67, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7]),
    "V_std": np.array([0.3, 0.2, 0.2, 0.2, 0.3, 0.25, 0.25]),
}


def plot_few_shot_adaptation_curves(
    results: dict,
    save_path: str = "few_shot_hierarchical_vi.png",
    default_label: str = "Dan",
    xlim: tuple = None,
    ylim: tuple = None,
    legend_mode: str = "auto",
    dpi: int = 300,
):
    """
    Plots few-shot-style R^2 learning curves for A_TAT and V_TAT with ±1 SD shaded bands,
    overlaid with the hardcoded GP Discrepancy Emulator reference curve.

    Parameters
    ----------
    results : dict
        Either a single result dict from `run_learning_curve_experiment` (containing
        'train_points', 'A_mean', 'A_std', 'V_mean', 'V_std') or a mapping
        `{legend_label: result_dict}` for multiple experiments.
    save_path : str, optional
        File path to save the figure (300 DPI). Pass `None` to skip saving.
    default_label : str, optional
        Legend label used when a single raw result dict is passed in `results`.
    xlim : tuple, optional
        `(xmin, xmax)` axis limits; auto-scaled when `None`.
    ylim : tuple, optional
        `(ymin, ymax)` axis limits; auto-scaled when `None`.
    legend_mode : {"auto", "inside", "outside"}, optional
        `"auto"` places legends inside each panel for <= 3 total curves and switches to a
        shared right-hand legend when plotting 4+ total curves.
    dpi : int, optional
        Resolution used when saving the figure.

    Returns
    -------
    fig, axes : matplotlib.figure.Figure, np.ndarray
    """
    required_keys = {"train_points", "A_mean", "A_std", "V_mean", "V_std"}
    if not isinstance(results, dict) or len(results) == 0:
        raise ValueError(
            "`results` must be a non-empty result dict or a {label: result_dict} mapping."
        )
    if legend_mode not in ("auto", "inside", "outside"):
        raise ValueError("`legend_mode` must be 'auto', 'inside', or 'outside'.")

    # Normalize single result dict vs. {label: result_dict} mapping
    if required_keys.issubset(results.keys()):
        experiments = {default_label: results}
    else:
        for label, res in results.items():
            if not isinstance(res, dict) or not required_keys.issubset(res.keys()):
                missing = (
                    required_keys - set(res.keys())
                    if isinstance(res, dict)
                    else required_keys
                )
                raise ValueError(
                    f"Experiment '{label}' is missing required keys: {sorted(missing)}"
                )
        experiments = results

    # Hardcoded GP Discrepancy Emulator reference curve
    reference_x = [10, 20, 40, 60]
    reference_data = [
        [0.92, 0.993, 0.998, 0.999],  # A_TAT
        [0.825, 0.984, 0.994, 0.996],  # V_TAT
    ]
    reference_specs = [
        {
            "label": "GP Discrepancy Emulator",
            "x": reference_x,
            "data": reference_data,
            "color": "r",
            "linestyle": "-",
            "marker": "o",
        },
    ]

    # Starts with pink; excludes red to stay distinct from the digi tap curves
    palette = [
        "#e377c2",
        "#1f77b4",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#17becf",
        "#8c564b",
        "#7f7f7f",
        "#bcbd22",
    ]
    band_alpha = 0.25 if len(experiments) == 1 else 0.16

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)

    panel_specs = [
        (axes[0], "A_mean", "A_std", 0, "(a) $A_{TAT}$"),
        (axes[1], "V_mean", "V_std", 1, "(b) $V_{TAT}$"),
    ]

    for ax, mean_key, std_key, r2_idx, panel_label in panel_specs:
        for idx, (label, res) in enumerate(experiments.items()):
            color = palette[idx % len(palette)]
            x = np.asarray(res["train_points"])
            mean = np.asarray(res[mean_key])
            std = np.asarray(res[std_key])

            ax.plot(
                x,
                mean,
                marker="o",
                color=color,
                linewidth=1.8,
                markersize=5.5,
                label=label,
            )
            ax.fill_between(
                x,
                mean - std,
                np.minimum(mean + std, 1.0),
                color=color,
                alpha=band_alpha,
            )

        for ref in reference_specs:
            ax.plot(
                ref["x"],
                ref["data"][r2_idx],
                color=ref["color"],
                linestyle=ref["linestyle"],
                marker=ref["marker"],
                linewidth=1.8,
                markersize=5.5,
                label=ref["label"],
            )

        ax.set_xlabel("Target training points", fontsize=11)
        ax.set_ylabel("$R^2$", fontsize=11)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.25)
        ax.set_title(panel_label, y=-0.26, fontsize=12, fontweight="bold")

    n_curves = len(experiments) + len(reference_specs)
    use_outside_legend = (
        legend_mode == "outside" or (legend_mode == "auto" and n_curves > 3)
    )

    if use_outside_legend:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=True,
        )
    else:
        for ax in axes:
            ax.legend(loc="lower right", frameon=True, fontsize=9)

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig, axes


def plot_test_diagnostics(
    test_data: dict,
    metrics: dict,
    max_errorbars: int = 400,
    save_path: str = None,
    dpi: int = 200,
):
    """Plot the 2x2 held-out test diagnostics figure.

    Top row: Observed vs. Predicted with 90% posterior predictive intervals.
    Bottom row: standardized predictive residual histograms against an ideal
    $\\mathcal{N}(0, 1)$ calibration curve.

    Parameters
    ----------
    test_data : dict
        Test inputs; must contain ``"flat_A_obs"`` and ``"flat_V_obs"`` (the same
        keys consumed by `hierarchical_vi.evaluate_test_fit`).
    metrics : dict
        Metrics mapping returned by `hierarchical_vi.evaluate_test_fit`:
        ``{"atria": res_A, "ventricles": res_V}``.
    max_errorbars : int, optional
        Max number of posterior-predictive error bars drawn per scatter panel;
        evenly subsampled when the test set is larger.
    save_path : str | None, optional
        If provided, the figure is saved to this path at `dpi`. Pass `None` to skip saving.

    Returns
    -------
    fig, axes : matplotlib.figure.Figure, np.ndarray (2x2)
    """
    res_A = metrics["atria"]
    res_V = metrics["ventricles"]

    y_true_A = np.asarray(test_data["flat_A_obs"])
    y_true_V = np.asarray(test_data["flat_V_obs"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    chambers = [
        ("Atria", y_true_A, res_A, "#1f77b4"),
        ("Ventricles", y_true_V, res_V, "#d95f02"),
    ]

    for col, (name, y_obs, res, color) in enumerate(chambers):
        # Top row: Observed vs. Predicted with 90% Posterior Predictive Intervals
        ax_top = axes[0, col]
        N = len(y_obs)
        if N > max_errorbars:
            eb_idx = np.linspace(0, N - 1, max_errorbars, dtype=int)
        else:
            eb_idx = np.arange(N)

        yerr = np.vstack([
            res["y_pred"][eb_idx] - res["q05"][eb_idx],
            res["q95"][eb_idx] - res["y_pred"][eb_idx],
        ])
        ax_top.errorbar(
            y_obs[eb_idx],
            res["y_pred"][eb_idx],
            yerr=yerr,
            fmt="none",
            ecolor=color,
            alpha=0.22,
            elinewidth=1.0,
            zorder=1,
        )
        ax_top.scatter(
            y_obs, res["y_pred"], s=14, color=color, alpha=0.55, edgecolors="none", zorder=2
        )

        lo = min(y_obs.min(), res["y_pred"].min())
        hi = max(y_obs.max(), res["y_pred"].max())
        pad = 0.05 * (hi - lo)
        ax_top.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.2, label="y = x")
        ax_top.set_xlim(lo - pad, hi + pad)
        ax_top.set_ylim(lo - pad, hi + pad)
        ax_top.set_xlabel(f"Observed {name}")
        ax_top.set_ylabel(f"Predicted {name} (Mean ± 90% PPI)")
        ax_top.set_title(
            f"{name} Test Fit\n"
            f"$R^2 = {res['r2']:.3f}$  |  RMSE = {res['rmse']:.3f}  |  90% Cov = {res['coverage_90']*100:.1f}%"
        )
        ax_top.grid(True, alpha=0.25)

        # Bottom row: Standardized Predictive Residuals vs. N(0, 1) Calibration Check
        ax_bot = axes[1, col]
        z_clipped = np.clip(res["z_resid"], -4.5, 4.5)
        ax_bot.hist(z_clipped, bins=35, density=True, color=color, alpha=0.55, edgecolor="white")
        grid = np.linspace(-4.0, 4.0, 200)
        ax_bot.plot(
            grid,
            np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi),
            "k--",
            lw=1.4,
            label="Ideal $\\mathcal{N}(0, 1)$",
        )
        ax_bot.set_xlabel("Standardized Residual $(y_{obs} - \\hat{y}) / \\sigma_{pred}$")
        ax_bot.set_ylabel("Density")
        ax_bot.set_title(f"{name} Uncertainty Calibration")
        ax_bot.legend(frameon=False)
        ax_bot.grid(True, alpha=0.25)

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    plt.show()

    return fig, axes


# ---------------------------------------------------------------------------
# Calibration / patient-level diagnostics (reliability curve & caterpillars)
# ---------------------------------------------------------------------------


def _load_cal_folds(cal_or_path: dict | str | Path) -> dict:
    """Loads a LOPO calibration dict from a pickle path or passes it through.

    Unwraps a top-level ``"folds"`` key when present, otherwise returns the
    object unchanged (e.g. the committed ``lopo_calibration_N*.pkl`` files,
    which map patient index -> {"A": ..., "V": ...} directly).
    """
    if isinstance(cal_or_path, (str, Path)):
        obj = pickle.loads(Path(cal_or_path).read_bytes())
    else:
        obj = cal_or_path
    return obj["folds"] if isinstance(obj, dict) and "folds" in obj else obj


def _resolve_cal_folds(cal_or_path: dict | str | Path, n_total: int) -> list:
    """Returns the list of per-patient fold dicts for a given training size.

    Supports both flat {patient: fold} dicts and {n_total: {patient: fold}}
    mappings; when the dict is flat, `n_total` is ignored (the pickle is
    already specialized to one training size).
    """
    raw = _load_cal_folds(cal_or_path)
    if isinstance(raw, dict) and 0 not in raw:
        if n_total not in raw:
            raise KeyError(
                f"n_total={n_total} not found. Available keys: {list(raw.keys())}"
            )
        folds = raw[n_total]
    else:
        folds = raw
    return [folds[p] for p in range(len(folds))]


def plot_reliability_curve(
    cal_or_path: dict | str | Path,
    n_total: int = 180,
    save_path: str | Path | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (5.5, 5.2),
):
    """Plots the reliability (calibration) curve: empirical coverage vs. nominal
    credibility level for A_TAT and V_TAT, averaged over LOPO folds.

    Parameters
    ----------
    cal_or_path : dict | str | Path
        LOPO calibration dict or a pickle path (``lopo_calibration_N*.pkl``),
        e.g. ``results/zero_shot_standardized_model/lopo_calibration_N180.pkl``.
    n_total : int
        Training size to select when the dict is keyed by ``{n_total: folds}``.
        Ignored for flat patient-keyed dicts.
    save_path : str | Path | None
        If provided, saves the figure (only when this function creates its own
        figure) at 300 DPI.
    ax : matplotlib.axes.Axes | None
        Optional pre-existing axes to draw into.

    Returns
    -------
    fig, ax : matplotlib.figure.Figure, matplotlib.axes.Axes
    """
    folds = _resolve_cal_folds(cal_or_path, n_total)
    J = len(folds)
    levels = np.array(sorted(folds[0]["A"]["coverage"].keys()))

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure

    ax.plot([0, 1], [0, 1], "k--", lw=1.3, label="Ideal calibration")
    for ch, label, color, marker in [
        ("A", "$A_{TAT}$", "#1f77b4", "o"),
        ("V", "$V_{TAT}$", "#d95f02", "s"),
    ]:
        cov = np.array(
            [np.mean([folds[p][ch]["coverage"][float(l)] for p in range(J)]) for l in levels]
        )
        ece = float(np.mean(np.abs(cov - levels)))
        cov90 = cov[np.isclose(levels, 0.9)][0] * 100
        ax.plot(
            levels,
            cov,
            f"{marker}-",
            color=color,
            lw=2.0,
            markersize=5.5,
            label=f"{label} (90% cov={cov90:.1f}%, ECE={ece:.3f})",
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Nominal Credibility Level")
    ax.set_ylabel("Empirical Coverage")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax.grid(True, alpha=0.25)

    if created_fig:
        if save_path is not None:
            fig.savefig(f"{save_path}", dpi=300, bbox_inches="tight")
        plt.show()

    return fig, ax
def plot_patient_mean_error_caterpillars(
    cal_or_path: dict | str | Path,
    n_total: int = 180,
    save_path: str | Path | None = None,
    axes: np.ndarray | list[plt.Axes] | tuple[plt.Axes, plt.Axes] | None = None,
    figsize: tuple[float, float] = (10.0, 5.2),
):
    """Caterpillar plot of standardized patient-mean errors (z-scores) for
    A_TAT and V_TAT, with shaded 90% (±1.645) and dotted 95% (±1.96) bands.
    Outliers (|z| > 1.645) are highlighted in red with their value annotated.

    Accepts the same `cal_or_path` / `n_total` conventions as
    `plot_reliability_curve`.

    Returns
    -------
    fig, axes : matplotlib.figure.Figure, np.ndarray
    """
    folds = _resolve_cal_folds(cal_or_path, n_total)
    J = len(folds)

    created_fig = axes is None
    if created_fig:
        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    else:
        if len(axes) != 2:
            raise ValueError(f"Expected 2 axes, got {len(axes)}.")
        fig = axes[0].figure

    for ax, ch, title, color in [
        (axes[0], "A", "$A_{TAT}$ Patient-Mean Error ($z$-score)", "#1f77b4"),
        (axes[1], "V", "$V_{TAT}$ Patient-Mean Error ($z$-score)", "#d95f02"),
    ]:
        z_vals = np.array([folds[p][ch]["patient_mean_z"] for p in range(J)])
        order = np.argsort(z_vals)
        y_pos = np.arange(J)

        # Shaded 90% (±1.645) and 95% (±1.96) bands
        ax.axvspan(-1.645, 1.645, color="#2ecc71", alpha=0.14, label="90% band ($\\pm 1.64$)")
        ax.axvline(-1.96, color="gray", linestyle=":", lw=1.0, alpha=0.7, label="95% band ($\\pm 1.96$)")
        ax.axvline(1.96, color="gray", linestyle=":", lw=1.0, alpha=0.7)
        ax.axvline(0.0, color="black", linestyle="--", lw=1.0)

        for yi, pid in zip(y_pos, order):
            zv = z_vals[pid]
            is_out = abs(zv) > 1.645
            col = "#c0392b" if is_out else color
            ax.hlines(yi, 0.0, zv, color=col, lw=1.6, alpha=0.75)
            ax.plot(zv, yi, "o", color=col, markersize=6, zorder=3)
            if is_out:
                offset = 0.18 if zv > 0 else -0.18
                ha = "left" if zv > 0 else "right"
                ax.text(
                    zv + offset,
                    yi,
                    f"{zv:+.1f}",
                    va="center",
                    ha=ha,
                    fontsize=8,
                    color="#c0392b",
                    fontweight="bold",
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"P{p}" for p in order], fontsize=8.5)
        ax.set_xlabel("Standardized Patient-Mean Error $( \\bar{y} - \\hat{\\bar{y}} ) / \\sigma_{\\mathrm{pred}}$")
        ax.set_title(title)
        xlim = max(3.2, float(np.max(np.abs(z_vals))) + 1.1)
        ax.set_xlim(-xlim, xlim)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)
        ax.grid(True, axis="x", alpha=0.25)

    if created_fig:
        if save_path is not None:
            fig.savefig(f"{save_path}", dpi=300, bbox_inches="tight")
        plt.show()

    return fig, axes
# ---------------------------------------------------------------------------
# Posterior shape-modulation weights & variance decomposition
# ---------------------------------------------------------------------------


def plot_ssm_shape_weights(
    samples: dict,
    save_path: str | Path | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (6.5, 4.9),
):
    """Plots posterior shape-modulation weights (mean, 50% & 90% CI) for each
    SSM mode, per target (baseline $\\alpha_j$ and 1/CV slope $\\beta_{j,1}$)
    and chamber (A_TAT / V_TAT).

    Parameters
    ----------
    samples : dict
        Posterior samples dict containing ``"shape_spatial_weights"`` of shape
        (S, 2 chambers, 2 targets, K_sub), as returned by
        `hierarchical_vi.get_all_posterior_samples`.
    save_path : str | Path | None
        If provided, saves the figure (only when this function creates its own
        figure) at 300 DPI.
    ax : matplotlib.axes.Axes | None
        Optional pre-existing axes to draw into.

    Returns
    -------
    fig, ax : matplotlib.figure.Figure, matplotlib.axes.Axes
    """
    w = np.asarray(samples["shape_spatial_weights"])  # (S, 2 chambers, 2 targets, K_sub)
    K_sub = w.shape[-1]

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure

    row_labels = []
    y_coords = []
    idx_pairs = [(0, k) for k in range(K_sub)] + [(1, k) for k in range(K_sub)]
    target_names = {0: r"$\alpha_j$", 1: r"$\beta_{j,1}$"}

    ax.axvline(0.0, color="black", linestyle="--", lw=1.1, zorder=1)
    ax.axhline(K_sub - 0.5, color="gray", linestyle=":", lw=1.0, alpha=0.7)

    for row_i, (t_idx, k_idx) in enumerate(idx_pairs):
        row_labels.append(f"{target_names[t_idx]} $\\leftarrow$ Mode {k_idx + 1}")
        y_coords.append(row_i)

        for ch, label, color, dy in [
            (0, "$A_{TAT}$", "#1f77b4", +0.16),
            (1, "$V_{TAT}$", "#d95f02", -0.16),
        ]:
            draws = w[:, ch, t_idx, k_idx]
            mean_v = float(np.mean(draws))
            q05, q25, q75, q95 = np.percentile(draws, [5, 25, 75, 95])
            lbl = label if row_i == 0 else None
            ax.hlines(row_i + dy, q05, q95, color=color, lw=1.6, alpha=0.75)
            ax.hlines(row_i + dy, q25, q75, color=color, lw=4.0, alpha=0.95)
            ax.plot(
                mean_v,
                row_i + dy,
                "o",
                color="white",
                markeredgecolor=color,
                markeredgewidth=1.8,
                markersize=6,
                label=lbl,
                zorder=4,
            )

    ax.set_yticks(y_coords)
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Posterior Shape Weight (Mean, 50% & 90% CI)")
    ax.set_title("SSM Shape Modulation Weights")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.grid(True, axis="x", alpha=0.25)

    if created_fig:
        if save_path is not None:
            fig.savefig(f"{save_path}", dpi=300, bbox_inches="tight")
        plt.show()

    return fig, ax


def _expand_to_2nd_degree(x: np.ndarray) -> np.ndarray:
    """NumPy mirror of `hierarchical_vi.expand_to_2nd_degree` (9 near-orthogonal
    polynomial terms), kept local so this module stays matplotlib/numpy-only."""
    x = np.asarray(x)
    x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
    return np.stack(
        [
            x0, x1, x2,                              # Linear (mean 0)
            x0**2 - 1.0, x1**2 - 1.0, x2**2 - 1.0,   # Centered squared (mean ~0)
            x0 * x1, x0 * x2, x1 * x2,               # Interactions (mean ~0)
        ],
        axis=-1,
    )
def plot_variance_decomposition(
    inputs: dict,
    samples: dict,
    save_path: str | Path | None = None,
    axes: np.ndarray | list[plt.Axes] | tuple[plt.Axes, plt.Axes] | None = None,
    figsize: tuple[float, float] = (9.0, 4.9),
):
    """Sequential variance decomposition for A_TAT and V_TAT:
    left panel = % of total TAT variance (Shared EP Physics / SSM Shape Modes /
    Unexplained Patient Effects / Residual Noise); right panel = % of
    non-physics variance (zoomed inter-patient view).

    Parameters
    ----------
    inputs : dict
        Model inputs (as returned by `hierarchical_vi.prepare_model_inputs`)
        with keys ``patient_indices``, ``ssm_modes``, ``flat_recip_atria``,
        ``flat_recip_ventricles``, ``flat_A_obs``, ``flat_V_obs``.
    samples : dict
        Posterior samples dict (as returned by
        `hierarchical_vi.get_all_posterior_samples`) containing
        ``shape_spatial_weights``, ``global_baseline_mean``,
        ``global_spatial_mean``, ``patient_baseline_A/V`` and
        ``patient_spatial_coefs_A/V``.
    save_path : str | Path | None
        If provided, saves the figure (only when this function creates its own
        figure) at 300 DPI.
    axes : tuple of 2 matplotlib.axes.Axes | None
        Optional pre-existing axes to draw into.

    Returns
    -------
    fig, axes : matplotlib.figure.Figure, np.ndarray
    """
    w = np.asarray(samples["shape_spatial_weights"])  # (S, 2 chambers, 2 targets, K_sub)
    K_sub = w.shape[-1]

    created_fig = axes is None
    if created_fig:
        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    else:
        if len(axes) != 2:
            raise ValueError(f"Expected 2 axes, got {len(axes)}.")
        fig = axes[0].figure

    # --- Compute Sequential Variance Decomposition ---
    p_idx = np.asarray(inputs["patient_indices"])
    ssm = np.asarray(inputs["ssm_modes"])[:, :K_sub]

    decomp_total = {}
    decomp_inter = {}
    for ch, name, x_key, y_key, b_key, s_key in [
        (0, "Atria\n($A_{TAT}$)", "flat_recip_atria", "flat_A_obs", "patient_baseline_A", "patient_spatial_coefs_A"),
        (1, "Ventricles\n($V_{TAT}$)", "flat_recip_ventricles", "flat_V_obs", "patient_baseline_V", "patient_spatial_coefs_V"),
    ]:
        poly = np.asarray(_expand_to_2nd_degree(inputs[x_key]))
        y = np.asarray(inputs[y_key])
        var_y = float(np.var(y))

        g_base = np.mean(np.asarray(samples["global_baseline_mean"])[:, ch])
        g_spat = np.mean(np.asarray(samples["global_spatial_mean"])[:, ch, :], axis=0)
        w_mean = np.mean(w[:, ch, :, :], axis=0)  # (2, K_sub)
        p_base = np.mean(np.asarray(samples[b_key]), axis=0)
        p_spat = np.mean(np.asarray(samples[s_key]), axis=0)

        mu_phys = g_base + poly @ g_spat
        mod = ssm @ w_mean.T  # (J, 2)
        mu_phys_ssm = mu_phys + mod[p_idx, 0] + mod[p_idx, 1] * poly[:, 0]
        mu_full = p_base[p_idx] + np.sum(p_spat[p_idx] * poly, axis=-1)

        r2_phys = 1.0 - float(np.mean((y - mu_phys) ** 2)) / var_y
        r2_ssm = 1.0 - float(np.mean((y - mu_phys_ssm) ** 2)) / var_y
        r2_full = 1.0 - float(np.mean((y - mu_full) ** 2)) / var_y

        f_phys = max(0.0, r2_phys)
        f_ssm = max(0.0, r2_ssm - r2_phys)
        f_rand = max(0.0, r2_full - r2_ssm)
        f_noise = max(0.0, 1.0 - r2_full)
        tot = f_phys + f_ssm + f_rand + f_noise
        decomp_total[name] = np.array([f_phys, f_ssm, f_rand, f_noise]) / tot * 100.0

        rem = max(f_ssm + f_rand + f_noise, 1e-8)
        decomp_inter[name] = np.array([f_ssm, f_rand, f_noise]) / rem * 100.0

    ch_names = list(decomp_total.keys())
    x_bars = np.arange(len(ch_names))

    # --- Panel 1: Total Variance Decomposition ---
    ax_t = axes[0]
    t_colors = ["#34495e", "#27ae60", "#e67e22", "#bdc3c7"]
    t_labels = ["Shared EP Physics", "SSM Shape Modes", "Unexplained Patient Effects", "Residual Noise"]
    bottom = np.zeros(len(ch_names))
    for i, (lbl, col) in enumerate(zip(t_labels, t_colors)):
        vals = np.array([decomp_total[n][i] for n in ch_names])
        ax_t.bar(x_bars, vals, bottom=bottom, width=0.52, color=col, edgecolor="white", label=lbl)
        for xi, v, b in zip(x_bars, vals, bottom):
            if v >= 6.0:
                ax_t.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals
    ax_t.set_xticks(x_bars)
    ax_t.set_xticklabels(ch_names, fontsize=9.5)
    ax_t.set_ylabel("% of Total TAT Variance")
    ax_t.set_ylim(0, 105)
    ax_t.set_title("Total Variance Decomposition")
    ax_t.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=True, fontsize=8)

    # --- Panel 2: Inter-Patient Variance Zoom ---
    ax_i = axes[1]
    i_colors = ["#27ae60", "#e67e22", "#bdc3c7"]
    i_labels = ["SSM Shape Modes", "Unexplained Patient Effects", "Residual Noise"]
    bottom = np.zeros(len(ch_names))
    for i, (lbl, col) in enumerate(zip(i_labels, i_colors)):
        vals = np.array([decomp_inter[n][i] for n in ch_names])
        ax_i.bar(x_bars, vals, bottom=bottom, width=0.52, color=col, edgecolor="white", label=lbl)
        for xi, v, b in zip(x_bars, vals, bottom):
            if v >= 5.0:
                ax_i.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals
    ax_i.set_xticks(x_bars)
    ax_i.set_xticklabels(ch_names, fontsize=9.5)
    ax_i.set_ylabel("% of Non-Physics Variance")
    ax_i.set_ylim(0, 105)
    ax_i.set_title("Inter-Patient Variance (Zoomed)")
    ax_i.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=True, fontsize=8)

    if created_fig:
        if save_path is not None:
            fig.savefig(f"{save_path}", dpi=300, bbox_inches="tight")
        plt.show()

    return fig, axes
# ---------------------------------------------------------------------------
# Few-shot adaptation of an outlier patient
# ---------------------------------------------------------------------------


def plot_outlier_adaptation(
    data: dict,
    n_target_list: tuple[int, ...] | None = None,
    save_path: str | Path | None = None,
    unit: str = "",
):
    """Plots observed-vs-predicted grids (with 90% PPI intervals) for each
    number of target training points used to adapt an outlier patient.

    Parameters
    ----------
    data : dict
        The dict produced by `hierarchical_vi.run_outlier_adaptation`
        (with ``"meta"`` and ``"runs"`` keys).
    n_target_list : tuple of int | None
        Target training sizes to display; defaults to all runs in `data`.
    save_path : str | Path | None
        If provided, saves ``{save_path}_p{target_p}.png`` at 300 DPI.
    unit : str
        Unit suffix appended to axis labels (e.g. ``"ms"``); empty to omit.

    Returns
    -------
    fig, axes : matplotlib.figure.Figure, np.ndarray
    """
    target_p = data["meta"]["target_p"]
    runs = data["runs"]
    if n_target_list is None:
        n_target_list = tuple(sorted(runs.keys()))

    n_rows = len(n_target_list)
    unit_suffix = f" ({unit})" if unit else ""

    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(7.8, 3.5 * n_rows + 1.0),
        squeeze=False,
        constrained_layout=True,
    )

    for col, (ch, name) in enumerate([
        ("A", "$A_{TAT}$"),
        ("V", "$V_{TAT}$"),
    ]):
        y_obs = np.asarray(data["y_true"][ch])
        all_lo = min(
            y_obs.min(),
            min(np.minimum(runs[n][ch]["q05"], runs[n][ch]["y_pred"]).min() for n in n_target_list),
        )
        all_hi = max(
            y_obs.max(),
            max(np.maximum(runs[n][ch]["q95"], runs[n][ch]["y_pred"]).max() for n in n_target_list),
        )
        pad = 0.06 * (all_hi - all_lo)
        lo, hi = all_lo - pad, all_hi + pad

        for row, n_tgt in enumerate(n_target_list):
            ax = axes[row, col]
            r = runs[n_tgt][ch]
            y_pred, q05, q95 = r["y_pred"], r["q05"], r["q95"]
            in_mask = (y_obs >= q05) & (y_obs <= q95)
            out_mask = ~in_mask

            ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, zorder=1)
            ax.vlines(y_obs[in_mask], q05[in_mask], q95[in_mask], color="#1f77b4", lw=1.0, alpha=0.5, zorder=2)
            ax.vlines(y_obs[out_mask], q05[out_mask], q95[out_mask], color="#c0392b", lw=1.2, alpha=0.8, zorder=3)
            ax.scatter(y_obs[in_mask], y_pred[in_mask], s=18, color="#1f77b4", alpha=0.85, zorder=4)
            ax.scatter(y_obs[out_mask], y_pred[out_mask], s=22, color="#c0392b", alpha=0.95, zorder=5)

            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.25)

            metrics = f"$R^2={r['r2']:.2f}$ | RMSE={r['rmse']:.1f} | Cov={r['cov90']*100:.0f}%"
            lbl = "Zero-Shot ($N_{\\mathrm{tgt}}=0$)" if n_tgt == 0 else f"$N_{{\\mathrm{{tgt}}}} = {n_tgt}$"
            title = f"{name}\n{lbl}\n{metrics}" if row == 0 else f"{lbl}\n{metrics}"
            ax.set_title(title, fontsize=9.2)

            ax.set_ylabel(f"Predicted {name}{unit_suffix}\n(Mean & 90% PPI)")
            if row == n_rows - 1:
                ax.set_xlabel(f"Observed {name}{unit_suffix}")
            else:
                ax.tick_params(labelbottom=False)

        handles = [
            Line2D([0], [0], marker="o", color="#1f77b4", lw=1.1, markersize=5, label="In 90% PPI"),
            Line2D([0], [0], marker="o", color="#c0392b", lw=1.2, markersize=5, label="Outside 90% PPI"),
            Line2D([0], [0], color="black", linestyle="--", lw=1.1, label="Ideal ($y = x$)"),
        ]
        axes[-1, col].legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.26),
            ncol=2,
            frameon=True,
            fontsize=8.5,
        )

    if save_path is not None:
        fig.savefig(f"{save_path}_p{target_p}.png", dpi=300, bbox_inches="tight")
    plt.show()
    return fig, axes
