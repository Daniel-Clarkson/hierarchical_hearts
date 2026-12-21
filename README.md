# Cardiac Digital Twin — Hierarchical EP Emulation

*hierarchical_hearts* — a **cardiac digital twin** project: hierarchical Bayesian
modelling for whole-heart electrophysiology emulation. A hierarchical
variational-inference (VI) model built in [NumPyro](https://numpyro.ai) learns a
population-level "digital twin" of cardiac activation from 19 patient meshes, so
new patients can be emulated from only a handful of simulations. The repo includes
the code and committed artifacts needed to reproduce the figures in `results/`.

![Generative graphical model of the cardiac digital-twin EP emulator](figs/model_dag.png)

*The generative model: population hyperparameters and SSM shape weights modulate
per-patient baselines and the leading $1/\mathrm{CV}$ conduction slope, while
higher-order polynomial coefficients share population-level priors; these generate
each patient's simulated activation times. (Regenerate with
`python figs/make_model_dag.py`.)*

## Quickstart

Requires Python **3.9+** (developed on 3.9.10) and the dependencies pinned in
[`uv.lock`](uv.lock) / [`pyproject.toml`](pyproject.toml).

```bash
# Option A: uv (recommended -- installs exact locked versions)
uv sync

# Option B: plain venv
python -m venv .venv && source .venv/bin/activate
pip install numpy jax numpyro optax matplotlib pandas
```

The electrophysiology dataset (~6.6 MB, 19 patients, from the
[Lanyon et al. reaction-eikonal EP cohort](https://zenodo.org/records/14639850)
simulated on Digital Tapestry meshes) is committed under
`Data/digital tapestry/`. Then verify your setup **before**
running anything expensive:

```bash
python vi_experiments.py doctor
```

`doctor` checks the environment, that all required model functions import from
`hierarchical_vi.py`, that the dataset loads (J=19 patients), and that the committed
replot artifacts are intact. It exits non-zero on any failure.

## Reproducing the figures

Everything runs through one CLI: `vi_experiments.py <command>`. The committed
figures in `results/` are **never overwritten** -- experiments default to
`results/cli/<cmd>/`, replots should be pointed at a scratch dir such as
`results/regenerated/`.

| Command | Reproduces / does | Cost (approx.) |
|---|---|---|
| `doctor` | Sanity-check environment & artifacts | seconds |
| `replot-zero-shot` | `zero_shot_curves.png/pdf` from committed curves pickle | seconds |
| `replot-few-shot` | `few_shot_hierarchical_vi_avg.png/pdf` from committed results pickle | seconds |
| `heldout-model` | In-sample fit with one fully held-out patient (metrics only) | minutes |
| `few-shot-patient` | Learning curve for a single patient (`--patient IDX`) | minutes |
| `zero-shot` | Zero-shot leave-one-patient-out experiment | hours -- resumable via pickle checkpoints |
| `few-shot-all` | Per-patient learning curves + average figure | hours -- resumable with `--resume` |
| `posterior-samples` | Fit/load the full-cohort model and dump all posterior sample sites (for the interpretability figures) | hours -- cached in `results/full_cohort_samples.pkl` |

```bash
# Reproduce the committed figures without any refitting:
python vi_experiments.py replot-zero-shot --out-dir results/regenerated
python vi_experiments.py replot-few-shot --out-dir results/regenerated

# Full experiments (defaults match the parameters of the committed figures):
python vi_experiments.py zero-shot     --seeds 0,1,2,3,4 --num-steps 10000
python vi_experiments.py few-shot-all  --seeds 0,1,2,3,4 --resume

# See all options for any command:
python vi_experiments.py <command> --help
```

## How the code is organized

- `hierarchical_vi.py` -- importable library module (side-effect free): data
  loading, the hierarchical VI model and guide, the calibrated fit routine,
  posterior sampling and R^2 / test-fit evaluation helpers.
- `plotting.py` -- figure plotting for all experiment outputs (R^2 learning
  curves with benchmark overlays, and test-set diagnostic figures). Matplotlib
  only; safe to import in notebooks without pulling in jax/numpyro.
- `vi_experiments.py` -- plain CLI with one subcommand per experiment/replot; it
  only wraps library calls with argument parsing, pickle checkpointing and result
  serialization. If a function the CLI depends on is renamed or removed upstream,
  `doctor` fails loudly listing what went missing.

## Repository layout

```
Data/digital tapestry/   EP dataset (X_EP.txt / Y.txt per patient + SSM modes CSVs)
results/                 committed figures (.png/.pdf) and the pickles they were plotted from
hierarchical_vi.py       library: hierarchical VI model, guides, fit routine, evaluation helpers
plotting.py              figure plotting for experiment outputs (learning curves, diagnostics)
vi_experiments.py        consolidated CLI (all experiments + replots)
```

## Data & license

**Code** is MIT licensed -- see [LICENSE](LICENSE).

**Data**: the committed EP dataset (`Data/digital tapestry/Whole-Heart Electrophysiology`,
19 patient meshes) is the reaction-eikonal EP cohort deposited on Zenodo:

> Lanyon C., Rodero C., Qayyum A., Baptiste T.M.G., Niederer S., Wilkinson R.,
> "Reaction-eikonal model of electrophysiology simulated on a virtual cohort of
> nineteen adult healthy four-chamber heart meshes from CT images",
> *Zenodo*, v1, 2025.
> DOI: [10.5281/zenodo.14639850](https://doi.org/10.5281/zenodo.14639850).
> Licensed under CC BY 4.0.

The underlying healthy-heart meshes come from the Digital Tapestry atlas:

> Rodero C. *et al.*, "Linking statistical shape models and simulated function in the
> healthy adult human heart", *PLoS Computational Biology* 17(4):e1008851, 2021.
> DOI: [10.1371/journal.pcbi.1008851](https://doi.org/10.1371/journal.pcbi.1008851).

**Benchmark curves**: the GP Discrepancy Emulator reference curves overlaid on
the zero-shot figure are from

> Lanyon C.W., Rodero C., Qayyum A., Baptiste T.M., Niederer S.A., Wilkinson R.D.,
> "Weaving the digital tapestry: methods for emulating cohorts of cardiac digital twins
> using Gaussian processes", *Annals of Biomedical Engineering* 54(2):514-530, 2026.
> DOI: [10.1007/s10439-025-03890-0](https://doi.org/10.1007/s10439-025-03890-0).
> (Hardcoded in `plotting.py` as `GP_DISCREPANCY_EMULATOR`.)
