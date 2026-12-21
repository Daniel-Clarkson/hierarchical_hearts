"""Figure plotting for hierarchical-hearts VI experiments.

Side-effect-free library split: this module owns everything matplotlib -- no
jax/numpyro/model code here, so figures can be regenerated without importing
the fitting stack (`hierarchical_vi.py`), and the CLI stays a thin driver
(`vi_experiments.py`).

Public helpers
--------------
plot_oos_curves
    Fig. 3-style LOPO R^2 vs. total training points for A_TAT/V_TAT. `curves`
    maps {legend_label: {"train_points", "A_mean", "A_std", "V_mean", "V_std"}};
    overlay the Lanyon et al. benchmark by passing it inside that mapping, e.g.
    ``{**curves, "Latent-feature Emulator": LATENT_FEATURE_EMULATOR}``.
plot_few_shot_adaptation_curves
    Fig. 5-style learning curves with ±1 SD bands and hardcoded digi-tap refs.
plot_test_diagnostics
    2x2 held-out test diagnostics (observed vs predicted + residual calibration),
    consuming the {"atria": ..., "ventricles": ...} metrics dict returned by
    `hierarchical_vi.evaluate_test_fit`.

Backward-compatible aliases: ``plot_fig3`` and ``plot_fig5``.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_oos_curves(
    curves: dict,
    style: str = "errorbar",  # "errorbar" (matches paper Fig. 3) or "band" (shaded ±1 SD)
    ylim: tuple = None,
    save_path: str = "fig3_lopo_comparison.png",
    dpi: int = 300,
):
    """
    Plots Fig. 3 style LOPO R^2 vs. total training points for A_TAT and V_TAT.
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

        ax.set_xlabel("Training points", fontsize=11)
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
# Annals of Biomedical Engineering 54(2):514-530 (2026). Hardcoded Latent-feature GP
# ensemble, overlaid on Fig. 3 in the committed results.
LATENT_FEATURE_EMULATOR = {
    "train_points": np.array([180, 270, 360, 450, 540, 630, 720]),
    "A_mean": np.array([0.491, 0.48, 0.48, 0.465, 0.43, 0.275, 0.4]),
    "A_std": np.array([0.75, 0.9, 0.9, 1.0, 1.2, 1.8, 1.0]),
    "V_mean": np.array([0.67, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7]),
    "V_std": np.array([0.3, 0.2, 0.2, 0.2, 0.3, 0.25, 0.25]),
}


def plot_few_shot_adaptation_curves(
    results: dict,
    save_path: str = "fig5_hierarchical_vi.png",
    default_label: str = "Dan",
    xlim: tuple = None,
    ylim: tuple = None,
    legend_mode: str = "auto",
    dpi: int = 300,
):
    """
    Plots Fig. 5 style R^2 learning curves for A_TAT and V_TAT with ±1 SD shaded bands,
    overlaid with hardcoded digi tap reference curves.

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

    # Hardcoded digi tap reference curves
    results2_x = [10, 20, 40, 60]
    results2 = [
        [[0.92, 0.993, 0.998, 0.999], [0.825, 0.984, 0.994, 0.996]],
        [[0.82, 0.983, 0.959, 0.996], [0.75, 0.991, 0.998, 0.994]],
    ]
    digi_tap_specs = [
        {
            "label": "digi tap - full cohort gp hyper",
            "x": results2_x,
            "data": results2[0],
            "color": "r",
            "linestyle": "-",
            "marker": "o",
        },
        {
            "label": "digi tap - single patient gp hyper",
            "x": results2_x,
            "data": results2[1],
            "color": "darkred",
            "linestyle": "--",
            "marker": "s",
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

        for ref in digi_tap_specs:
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

        ax.set_xlabel("training points", fontsize=11)
        ax.set_ylabel("$R^2$", fontsize=11)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.set_title(panel_label, y=-0.26, fontsize=12, fontweight="bold")

    n_curves = len(experiments) + len(digi_tap_specs)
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


# Backward-compatible aliases (legacy names used by older scripts/docs)
plot_fig3 = plot_oos_curves
plot_fig5 = plot_few_shot_adaptation_curves
