#!/usr/bin/env python
"""Consolidated CLI for the hierarchical-heart VI experiments.

Every experiment and figure in ``results/`` is reproduced with plain imports of
the library module ``hierarchical_vi.py``, which is side-effect free on import.
This file only adds argument parsing, checkpoint/resume plumbing and result
serialization around upstream calls -- all model code lives in the library.

Subcommands (see ``python vi_experiments.py <cmd> --help``)
-----------------------------------------------------------
zero-shot       Zero-shot leave-one-patient-out experiment. Checkpoints after
                every (train-size, patient) pair into a pickle; rerunning resumes.
few-shot-all    Per-patient learning curves for all patients + average figure
                (reproduces few_shot_hierarchical_vi_avg.png). Resumable via
                its pickle.
few-shot-patient Learning curve for a single target patient.
heldout-model   In-sample fit with one fully held-out patient; draws posterior
                samples and prints out-of-sample R^2 for the held-out patient
                (no committed figure).
posterior-samples Fit (or load) the full-cohort model and dump every posterior
                sample site to a pickle for the interpretability figures.
replot-zero-shot Regenerate zero_shot_curves.png/pdf from an existing curves
                pickle (no fitting needed) -- reproduces the committed figure.
replot-few-shot Regenerate few_shot_hierarchical_vi_avg.png/pdf from the
                committed average-results pickle (no fitting needed).
doctor          Sanity-check Python/deps, library imports, dataset and committed
                artifacts without fitting; exits non-zero on any failure. Run first.

Examples
--------
    # Reproduce the committed figures without any expensive refitting:
    .venv/bin/python vi_experiments.py replot-zero-shot --out-dir results/regenerated
    .venv/bin/python vi_experiments.py replot-few-shot --out-dir results/regenerated

    # Full experiments (defaults match the parameters used for committed figures):
    .venv/bin/python vi_experiments.py zero-shot    --out-dir results/cli/zero_shot
    .venv/bin/python vi_experiments.py few-shot-all --out-dir results/cli/few_shot_all
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

import hierarchical_vi as hvi
import plotting as viz

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"

# Public names this CLI relies on; `doctor` verifies them so an upstream rename fails loudly.
REQUIRED_DEFS = (
    "load_electrophysiology_data",
    "prepare_model_inputs",
    "split_long_format_data",
    "hierarchical_ep_model_vi",
    "structured_hierarchical_guide",
    "fit_calibrated_vi",
    "get_all_posterior_samples",
    "expand_to_2nd_degree",
    "evaluate_test_fit",
    "compute_unseen_posterior_r2_draws",
    "slice_inputs_by_indices",
    "run_zero_shot_lopo_experiment",
    "aggregate_zero_shot_results",
    "run_learning_curve_experiment",
    "compute_posterior_r2_draws",
    "aggregate_results",
    "fit_or_load_full_cohort",
)

# Figure-plotting helpers, checked separately since they live in plotting.py.
REQUIRED_PLOTTING = (
    "plot_oos_curves",
    "plot_few_shot_adaptation_curves",
    "plot_test_diagnostics",
    "GP_DISCREPANCY_EMULATOR",
)


def resolve_data_dir(cli_value=None):
    """Locate the electrophysiology data directory."""
    if cli_value:
        path = Path(cli_value).expanduser()
        if not path.is_dir():
            raise SystemExit(f"--data-dir not found: {path}")
        return path
    path = REPO_ROOT / "Data" / "digital tapestry" / "Whole-Heart Electrophysiology"
    if not path.is_dir():
        raise SystemExit(
            f"Default data directory not found: {path}. "
            "Check the repo checkout is complete, or pass --data-dir explicitly."
        )
    return path


def load_inputs(data_dir, n_modes=9):
    """Load EP data + SSM weights and truncate shape modes to the first *n_modes*.

    The committed figures use the top-9 (highest-variance) statistical shape modes.
    Modes are ordered by decreasing variance in ``modes_weights.csv``, so slicing
    ``[:, :9]`` is equivalent to explicit variance selection. Pass n_modes=None to
    keep all 18 raw modes.
    """
    data_dict = hvi.load_electrophysiology_data(data_dir)
    if not data_dict:
        raise SystemExit(f"No patient folders with X_EP.txt/Y.txt found in {data_dir}")
    inputs = hvi.prepare_model_inputs(data_dict)
    if n_modes is not None:
        inputs["ssm_modes"] = np.asarray(inputs["ssm_modes"])[:, :n_modes]
    return inputs


def _int_list(csv):
    values = [int(x) for x in csv.split(",") if x.strip()]
    if not values:
        raise argparse.ArgumentTypeError(f"empty integer list: {csv!r}")
    return values


# ---------------------------------------------------------------------------
# zero-shot -- leave-one-patient-out
# ---------------------------------------------------------------------------

def cmd_zero_shot(args):
    inputs = load_inputs(resolve_data_dir(args.data_dir), args.n_modes)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_points = (
        _int_list(args.train_points) if args.train_points else list(range(180, 721, 90))
    )
    ckpt_path = out_dir / "zero_shot_lopo_raw.pkl"
    print(f"[zero-shot] {len(train_points)} train sizes x {inputs['J']} held-out meshes, "
          f"seeds={tuple(_int_list(args.seeds))}, num_steps={args.num_steps}")
    if ckpt_path.exists():
        print(f"[zero-shot] resuming from existing checkpoint: {ckpt_path}")

    raw = hvi.run_zero_shot_lopo_experiment(
        inputs,
        total_train_points=train_points,
        seeds=tuple(_int_list(args.seeds)),
        num_steps=args.num_steps,
        test_size_per_mesh=(None if args.test_size_per_mesh is None or args.test_size_per_mesh <= 0
                            else args.test_size_per_mesh),
        ckpt_path=str(ckpt_path),
    )

    curves = {"Hierarchical VI (LOPO)": hvi.aggregate_zero_shot_results(raw, train_points)}
    if args.with_emulator:
        emulator_pkl = Path(args.with_emulator) if args.with_emulator != "auto" else (
            RESULTS_DIR / "zero_shot_standardized_model" / "zero_shot_curves.pkl")
        curves["GP Discrepancy Emulator"] = pickle.loads(emulator_pkl.read_bytes())[
            "GP Discrepancy Emulator"]

    curves_path = out_dir / "zero_shot_aggregated_curves.pkl"
    curves_path.write_bytes(pickle.dumps(curves))
    for ext in (".png", ".pdf"):
        save = out_dir / (args.figure_stem + ext)
        viz.plot_oos_curves(curves, style=args.style, save_path=str(save), dpi=args.dpi)
        print(f"[zero-shot] wrote {save}")
    print(f"[zero-shot] wrote {curves_path}")


def cmd_replot_zero_shot(args):
    curves = pickle.loads(Path(args.curves_pkl).expanduser().read_bytes())
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        save = out_dir / ("zero_shot_curves" + ext)
        viz.plot_oos_curves(curves, style=args.style, save_path=str(save), dpi=args.dpi)
        print(f"[replot-zero-shot] wrote {save}")


# ---------------------------------------------------------------------------
# few-shot -- learning curves
# ---------------------------------------------------------------------------

def _run_few_shot_patient(inputs, patient, train_points, seeds, num_steps, train_pct):
    result = hvi.run_learning_curve_experiment(
        inputs,
        source_patient=None,          # use all other patients as sources
        target_patient=patient,
        train_points=train_points,
        seeds=tuple(seeds),
        num_steps=num_steps,
        train_pct=train_pct,
    )
    for tp, a, v in zip(result["train_points"], result["A_mean"], result["V_mean"]):
        print(f"  n={tp:>3} | A_TAT R2 = {a:+.4f} | V_TAT R2 = {v:+.4f}")
    return result


def cmd_few_shot_all(args):
    inputs = load_inputs(resolve_data_dir(args.data_dir), args.n_modes)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_points = _int_list(args.train_points) if args.train_points else [1, 2, 5, 10, 20, 40, 60]
    seeds = tuple(_int_list(args.seeds))
    per_patient_path = out_dir / "few_shot_per_patient_results.pkl"

    per_patient = {}
    if args.resume and per_patient_path.exists():
        per_patient = pickle.loads(per_patient_path.read_bytes())
        print(f"[few-shot-all] resuming {len(per_patient)}/{inputs['J']} patients from {per_patient_path}")

    for patient in range(inputs["J"]):
        if patient in per_patient:
            print(f"Patient {patient} (skipped, checkpoint)")
            continue
        print(f"Patient {patient}:")
        try:
            per_patient[patient] = _run_few_shot_patient(
                inputs, patient, train_points, seeds, args.num_steps, args.train_pct)
        except Exception as exc:  # keep the ensemble resumable
            print(f"[few-shot-all] patient {patient} failed ({exc!r}); continuing")
            continue
        per_patient_path.write_bytes(pickle.dumps(per_patient))

    if not per_patient:
        raise SystemExit("[few-shot-all] no patients completed; nothing to aggregate.")

    results = [per_patient[p] for p in sorted(per_patient)]
    avg = hvi.aggregate_results(results, std_mode=args.std_mode)
    (out_dir / "few_shot_avg_results.pkl").write_bytes(pickle.dumps(avg))

    label = f"Hierarchical VI ({len(results)}-patient avg)"
    for ext in (".png", ".pdf"):
        save = out_dir / ("few_shot_hierarchical_vi_avg" + ext)
        viz.plot_few_shot_adaptation_curves(avg, default_label=label, save_path=str(save), dpi=args.dpi)
        print(f"[few-shot-all] wrote {save}")
    print(f"[few-shot-all] wrote {out_dir / 'few_shot_avg_results.pkl'}")


def cmd_few_shot_patient(args):
    inputs = load_inputs(resolve_data_dir(args.data_dir), args.n_modes)
    train_points = _int_list(args.train_points) if args.train_points else [1, 2, 5, 10, 20, 40, 60]

    print(f"Learning Curve Experiment: Patient {args.patient} (Target)")
    result = _run_few_shot_patient(
        inputs, args.patient, train_points, tuple(_int_list(args.seeds)),
        args.num_steps, args.train_pct)

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"few_shot_patient{args.patient}.pkl").write_bytes(pickle.dumps(result))
    save = out_dir / f"few_shot_patient{args.patient}.png"
    viz.plot_few_shot_adaptation_curves(
        result, default_label=f"Hierarchical VI (Patient {args.patient})",
        save_path=str(save), dpi=args.dpi)
    print(f"[few-shot-patient] wrote {save}")


def cmd_replot_few_shot(args):
    avg = pickle.loads(Path(args.avg_pkl).expanduser().read_bytes())
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        save = out_dir / ("few_shot_hierarchical_vi_avg" + ext)
        viz.plot_few_shot_adaptation_curves(avg, default_label="Hierarchical VI (19-patient avg)",
                       save_path=str(save), dpi=args.dpi)
        print(f"[replot-few-shot] wrote {save}")


# ---------------------------------------------------------------------------
# posterior-samples -- full-cohort posterior draws for interpretability figures
# ---------------------------------------------------------------------------

def cmd_posterior_samples(args):
    """Fit (or load) the full-cohort model and dump all posterior sample sites."""
    inputs = load_inputs(resolve_data_dir(args.data_dir), args.n_modes)
    ckpt_path = Path(args.ckpt_path).expanduser()
    if ckpt_path.exists():
        print(f"[posterior-samples] loading existing checkpoint: {ckpt_path}")
    else:
        print(f"[posterior-samples] fitting full-cohort model ({args.num_steps} steps, "
              f"seed={args.seed}); this takes a while...")

    samples = hvi.fit_or_load_full_cohort(
        inputs,
        num_steps=args.num_steps,
        lr=args.lr,
        num_samples=args.num_samples,
        seed=args.seed,
        ckpt_path=str(ckpt_path),
        max_ssm_modes=args.max_ssm_modes,
    )
    print(f"[posterior-samples] {len(samples)} sample sites, "
          f"{len(next(iter(samples.values())))} draws each")
    print(f"[posterior-samples] wrote {ckpt_path}")


# ---------------------------------------------------------------------------
# held-out model -- in-sample fit with one fully held-out patient
# ---------------------------------------------------------------------------

def cmd_heldout_model(args):
    """In-sample fit on all patients except one fully held-out patient.

    Trains on all patients except ``--patient`` (each patient is one mesh), then
    draws posterior samples and computes out-of-sample R^2 for the held-out
    patient's observations via compute_unseen_posterior_r2_draws -- the same
    pattern used inside run_zero_shot_lopo_experiment.
    """
    inputs = load_inputs(resolve_data_dir(args.data_dir), args.n_modes)

    J = int(inputs["J"])
    patient = args.patient if args.patient is not None else J - 1  # default: last patient
    print(f"[heldout-model] holding out Patient {patient} of {J}")

    p_indices = np.asarray(inputs["patient_indices"])
    train_idx = np.flatnonzero(p_indices != patient)
    test_idx = np.flatnonzero(p_indices == patient)

    train_data = hvi.slice_inputs_by_indices(inputs, train_idx.astype(np.int32))
    test_data = hvi.slice_inputs_by_indices(inputs, test_idx.astype(np.int32))

    svi_result, _ = hvi.fit_calibrated_vi(
        data=train_data, num_steps=args.num_steps, lr=args.lr, seed=args.seed)
    samples = hvi.get_all_posterior_samples(
        svi_result, data=train_data, num_samples=args.num_samples, seed=args.seed + 1)

    r2_A_draws, r2_V_draws = hvi.compute_unseen_posterior_r2_draws(
        samples, test_data, seed=args.seed + 100 + patient)

    print(f"[heldout-model] held-out Patient {patient} | "
          f"A_TAT R^2 = {np.mean(r2_A_draws):+.4f} +/- {np.std(r2_A_draws):.4f} | "
          f"V_TAT R^2 = {np.mean(r2_V_draws):+.4f} +/- {np.std(r2_V_draws):.4f}")

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"heldout_patient{patient}.pkl").write_bytes(pickle.dumps(
        {"patient": patient, "A_draws": r2_A_draws, "V_draws": r2_V_draws}))


def cmd_doctor(args):
    """Cheap, no-fitting check that this clone can reproduce the committed figures."""
    failures = []

    def ok(msg):
        print(f"  [OK]   {msg}")

    def fail(msg):
        failures.append(msg)
        print(f"  [FAIL] {msg}")

    print("[doctor] environment")
    print(f"  python   : {sys.version.split()[0]} ({Path(sys.executable)})")
    print(f"  repo root: {REPO_ROOT}")

    print("[doctor] library import (hierarchical_vi)")
    try:
        missing = [r for r in REQUIRED_DEFS if not hasattr(hvi, r)]
        if missing:
            fail(f"hierarchical_vi no longer exports: {missing}")
        else:
            ok(f"all {len(REQUIRED_DEFS)} required functions importable from hierarchical_vi")
    except Exception as exc:
        fail(f"could not import hierarchical_vi (missing deps or renamed defs?): {exc!r}")

    print("[doctor] plotting module")
    try:
        missing = [r for r in REQUIRED_PLOTTING if not hasattr(viz, r)]
        if missing:
            fail(f"plotting no longer exports: {missing}")
        else:
            ok(f"all {len(REQUIRED_PLOTTING)} plotting helpers importable from plotting")
    except Exception as exc:
        fail(f"could not import plotting (missing matplotlib?): {exc!r}")

    print("[doctor] electrophysiology dataset")
    try:
        data_dir = resolve_data_dir(args.data_dir)
        ok(f"data dir found: {data_dir}")
        inputs = load_inputs(data_dir, args.n_modes)
        modes_shape = np.asarray(inputs["ssm_modes"]).shape
        if modes_shape[1] != args.n_modes:
            fail(f"expected {args.n_modes} SSM shape modes, got {modes_shape[1]}")
        else:
            ok(f"loaded J={inputs['J']} patients, {len(inputs['patient_indices'])} obs rows, "
               f"{modes_shape[1]} SSM shape modes")
    except SystemExit as exc:
        fail(str(exc))

    print("[doctor] committed replot artifacts")
    artifact_checks = (
        (RESULTS_DIR / "zero_shot_standardized_model" / "zero_shot_curves.pkl",
         ("Hierarchical VI (LOPO)", "GP Discrepancy Emulator")),
        (RESULTS_DIR / "few_shot_standardized_model" / "few_shot_avg_results.pkl",
         ("train_points", "A_mean", "A_std", "V_mean", "V_std")),
    )
    for path, required_keys in artifact_checks:
        try:
            obj = pickle.loads(path.read_bytes())
            missing = [k for k in required_keys if k not in obj]
            if missing:
                fail(f"{path} is missing keys: {missing}")
            else:
                ok(f"{path.relative_to(REPO_ROOT)} contains all required keys")
        except Exception as exc:
            fail(f"could not load {path}: {exc!r}")

    print()
    if failures:
        print(f"[doctor] {len(failures)} check(s) FAILED -- resolve the issues above "
              f"before running experiments.")
        return 1
    print("[doctor] all checks passed. Suggested first run (instant, no fitting):")
    print("    python vi_experiments.py replot-zero-shot --out-dir results/regenerated")
    print("    python vi_experiments.py replot-few-shot --out-dir results/regenerated")
    return 0


def _add_common(sub):
    sub.add_argument("--data-dir", default=None, help="electrophysiology data directory")
    sub.add_argument("--out-dir", required=False, help="output dir (default: results/cli/<cmd>)")
    sub.add_argument("--n-modes", type=int, default=9, help="SSM shape modes to keep (top-k)")
    sub.add_argument("--dpi", type=int, default=300)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="vi_experiments.py", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest="command", required=True)

    p = subs.add_parser("zero-shot", help="zero-shot leave-one-patient-out experiment")
    _add_common(p)
    p.add_argument("--train-points", type=_int_list, default=None,
                   help="comma-separated total training sizes (default: 180..720 step 90)")
    p.add_argument("--seeds", type=_int_list, default=[0, 1, 2, 3, 4], help="comma-separated seeds")
    p.add_argument("--num-steps", type=int, default=10_000)
    p.add_argument("--test-size-per-mesh", type=int, default=36,
                   help="held-out obs per mesh; <=0 keeps everything as train pool")
    p.add_argument("--figure-stem", default="zero_shot_curves")
    p.add_argument("--style", choices=["errorbar", "band"], default="errorbar")
    p.add_argument("--with-emulator", nargs="?", const="auto", default=None, metavar="CURVES_PKL",
                   help="overlay committed GP Discrepancy Emulator curve (from pickle if given)")
    p.set_defaults(func=cmd_zero_shot)

    p = subs.add_parser("few-shot-all", help="per-patient learning curves + average figure")
    _add_common(p)
    p.add_argument("--train-points", type=_int_list, default=None)
    p.add_argument("--seeds", type=_int_list, default=[0, 1, 2, 3, 4],
                   help="comma-separated seeds (default: 0,1,2,3,4)")
    p.add_argument("--num-steps", type=int, default=10_000)
    p.add_argument("--train-pct", type=float, default=0.2222223,
                   help="fraction of each source mesh used for training (0.2222 = 40/180 -> 720 total)")
    p.add_argument("--std-mode", choices=["mean_of_stds", "between_patients", "pooled"],
                   default="mean_of_stds")
    p.add_argument("--resume", action="store_true", help="reuse existing per-patient checkpoint")
    p.set_defaults(func=cmd_few_shot_all)

    p = subs.add_parser("few-shot-patient", help="learning curve for a single patient")
    _add_common(p)
    p.add_argument("--patient", type=int, default=18, metavar="IDX")
    p.add_argument("--train-points", type=_int_list, default=None)
    p.add_argument("--seeds", type=_int_list, default=[0, 1, 2, 3, 4])
    p.add_argument("--num-steps", type=int, default=10_000)
    p.add_argument("--train-pct", type=float, default=0.2222223,
                   help="fraction of each source mesh used for training (0.2222 = 40/180 -> 720 total)")
    p.set_defaults(func=cmd_few_shot_patient)

    p = subs.add_parser("heldout-model", help="fit on all-but-one patient; held-out R^2")
    _add_common(p)
    p.add_argument("--patient", type=int, default=None, metavar="IDX",
                   help="held-out patient index (default: last)")
    p.add_argument("--num-steps", type=int, default=10_000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-samples", type=int, default=1000)
    p.set_defaults(func=cmd_heldout_model)

    p = subs.add_parser("posterior-samples",
                        help="fit/load full-cohort model and dump all posterior sample sites")
    _add_common(p)
    p.add_argument("--num-steps", type=int, default=10_000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-samples", type=int, default=1000)
    p.add_argument("--max-ssm-modes", type=int, default=None,
                   help="limit SSM shape modes modulating patient coefficients (default: min(K, 3))")
    p.add_argument("--ckpt-path", default=str(RESULTS_DIR / "full_cohort_samples.pkl"))
    p.set_defaults(func=cmd_posterior_samples)

    p = subs.add_parser("replot-zero-shot", help="regenerate the zero-shot curves from a pickle")
    p.add_argument("--curves-pkl", default=str(RESULTS_DIR / "zero_shot_standardized_model"
                                               / "zero_shot_curves.pkl"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--style", choices=["errorbar", "band"], default="errorbar")
    p.add_argument("--dpi", type=int, default=300)
    p.set_defaults(func=cmd_replot_zero_shot)

    p = subs.add_parser("replot-few-shot", help="regenerate the few-shot average from committed pickle")
    p.add_argument("--avg-pkl", default=str(RESULTS_DIR / "few_shot_standardized_model"
                                            / "few_shot_avg_results.pkl"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--dpi", type=int, default=300)
    p.set_defaults(func=cmd_replot_few_shot)

    p = subs.add_parser("doctor", help="sanity-check environment and artifacts (no fitting)")
    p.add_argument("--data-dir", default=None, help="electrophysiology data directory")
    p.add_argument("--n-modes", type=int, default=9, help="SSM shape modes to keep (top-k)")
    p.set_defaults(func=cmd_doctor)

    return parser


COMMANDS = ("zero-shot", "few-shot-all", "few-shot-patient", "heldout-model",
            "posterior-samples", "replot-zero-shot", "replot-few-shot", "doctor")


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")  # headless-safe before any figure code runs

    args = build_parser().parse_args(argv)
    if getattr(args, "out_dir", None) is None:
        args.out_dir = str(RESULTS_DIR / "cli" / args.command.replace("-", "_"))
    print(f"[vi_experiments] command={args.command}")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())