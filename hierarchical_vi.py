"""Hierarchical variational-inference model for whole-heart electrophysiology (EP).

Importable library module -- importing this file has no side effects. It provides:

* data loading (``load_electrophysiology_data``, ``prepare_model_inputs``),
* the hierarchical VI model and guide, fitting and posterior sampling
  (``hierarchical_ep_model_vi``, ``structured_hierarchical_guide``,
  ``fit_calibrated_vi``, ``get_all_posterior_samples``),
* evaluation helpers (R^2 draws for unseen patients / held-out observations).

Figure drawing lives in `plotting.py`; this module contains no plotting code.

Experiment drivers live in ``vi_experiments.py`` -- see
``python vi_experiments.py --help``.

Dataset: Rodero et al., "Linking statistical shape models and simulated function
in the healthy adult human heart", PLoS Computational Biology 17(4):e1008851, 2021.
"""
from __future__ import annotations

import math
import pickle
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import optax
import pandas as pd
from numpyro.distributions import constraints, transforms
from numpyro.infer import Predictive, SVI, Trace_ELBO


def load_electrophysiology_data(base_dir: Path) -> Dict[str, pd.DataFrame]:
    """
    Loads whole-heart electrophysiology data from folders and merges 
    simulation runs with patient statistical shape model (SSM) weights.
    """
    weights_path = base_dir / "modes_weights.csv"
    y_labels = ['A_TAT', 'V_TAT']
    x_labels = ['CV_ventricles', 'k_ventricles', 'k_FEC', 'CV_atria', 'k_atria', 'k_BB']

    df_weights = pd.read_csv(weights_path) if weights_path.exists() else None
    data_dict = {}

    for folder in base_dir.iterdir():
        if folder.is_dir() and folder.name.isdigit():
            x_path = folder / "X_EP.txt"
            y_path = folder / "Y.txt"
            
            if x_path.exists() and y_path.exists():
                df_x = pd.read_csv(x_path, sep=r'\s+', header=None, names=x_labels)
                df_y = pd.read_csv(y_path, sep=r'\s+', header=None, names=y_labels)
                df_combined = pd.concat([df_x, df_y], axis=1)

                # Attach shape weights matching Mesh_ID
                if df_weights is not None:
                    mesh_id = int(folder.name)
                    matching_row = df_weights[df_weights['Mesh_ID'] == mesh_id]
                    if not matching_row.empty:
                        patient_weights = matching_row.drop(columns=['Mesh_ID']).values[0]
                        mode_cols = [f'Mode{i}' for i in range(1, len(patient_weights) + 1)]
                        df_combined[mode_cols] = patient_weights

                data_dict[folder.name] = df_combined

    return data_dict

def prepare_model_inputs(data_dict: Dict[str, pd.DataFrame]) -> Dict[str, jnp.ndarray]:
    """
    Transforms data_dict entries into structured JAX tensors formatted for NumPyro.
    Calculates reciprocal conduction velocities (1 / CV).
    Standardizes target variables and SSM modes (Z-score) to fix prior scale mismatch.
    Outputs flat arrays with patient indices for long-format likelihood.
    """
    patient_ids = sorted(data_dict.keys())
    J = len(patient_ids)
    sample_df = data_dict[patient_ids[0]]
    
    mode_cols = [c for c in sample_df.columns if c.startswith('Mode')]
    atria_ep_cols = ['CV_atria', 'k_atria', 'k_BB']
    vent_ep_cols = ['CV_ventricles', 'k_ventricles', 'k_FEC']

    ssm_modes = []
    flat_recip_atria, flat_recip_vent = [], []
    flat_A_TAT, flat_V_TAT = [], []
    patient_indices = []

    for p_idx, pid in enumerate(patient_ids):
        df = data_dict[pid]
        ssm_modes.append(df[mode_cols].iloc[0].values)
        
        # 1. Feature Engineering (Reciprocals)
        flat_recip_atria.append(1.0 / df[atria_ep_cols].values)
        flat_recip_vent.append(1.0 / df[vent_ep_cols].values)
        
        # 2. Extract Raw Targets
        flat_A_TAT.append(df['A_TAT'].values)
        flat_V_TAT.append(df['V_TAT'].values)
        
        # 3. Track patient indices for long format mapping
        patient_indices.extend([p_idx] * len(df))

    # Concatenate lists into unified 1D/2D arrays
    ssm_modes = np.stack(ssm_modes)
    
    # NEW: Standardize (Z-Score) SSM Modes
    ssm_modes = (ssm_modes - ssm_modes.mean(axis=0)) / ssm_modes.std(axis=0)
    
    flat_recip_atria = np.concatenate(flat_recip_atria, axis=0)
    flat_recip_vent = np.concatenate(flat_recip_vent, axis=0)
    flat_A_TAT = np.concatenate(flat_A_TAT, axis=0)
    flat_V_TAT = np.concatenate(flat_V_TAT, axis=0)
    
    # 4. Standardize (Z-Score) Target Variables
    A_mean, A_std = flat_A_TAT.mean(), flat_A_TAT.std()
    V_mean, V_std = flat_V_TAT.mean(), flat_V_TAT.std()
    
    flat_A_TAT_z = (flat_A_TAT - A_mean) / A_std
    flat_V_TAT_z = (flat_V_TAT - V_mean) / V_std

    # Standardize reciprocal EP inputs so intercept = patient mean TAT
    atria_x_mean, atria_x_std = flat_recip_atria.mean(axis=0), flat_recip_atria.std(axis=0)
    vent_x_mean, vent_x_std = flat_recip_vent.mean(axis=0), flat_recip_vent.std(axis=0)
    flat_recip_atria = (flat_recip_atria - atria_x_mean) / atria_x_std
    flat_recip_vent = (flat_recip_vent - vent_x_mean) / vent_x_std

    return {
        "J": J,
        "patient_indices": jnp.array(patient_indices, dtype=jnp.int32),
        "ssm_modes": jnp.array(ssm_modes, dtype=jnp.float32),
        "flat_recip_atria": jnp.array(flat_recip_atria, dtype=jnp.float32),
        "flat_recip_ventricles": jnp.array(flat_recip_vent, dtype=jnp.float32),
        
        # Pass the standardized targets into the model
        "flat_A_obs": jnp.array(flat_A_TAT_z, dtype=jnp.float32),
        "flat_V_obs": jnp.array(flat_V_TAT_z, dtype=jnp.float32),
        
        # Export the scaling parameters so you can inverse-transform predictions later
        "A_mean": float(A_mean), "A_std": float(A_std),
        "V_mean": float(V_mean), "V_std": float(V_std)
    }


def split_long_format_data(
    data: dict,
    patient_idx: List[int],
    train_pct: float = 0.8,
    rng_key: jax.random.PRNGKey = None,
) -> Tuple[dict, dict]:
    """
    Splits long-format dataset entries (1D arrays with patient_indices) into
    train and test dictionaries.

    Parameters
    ----------
    data : dict
        Output dictionary from prepare_model_inputs containing 'patient_indices',
        'flat_recip_atria', 'flat_A_obs', 'flat_V_obs', etc.
    patient_idx : List[int]
        Indices of patients to include in the split logic. Patients not in this list
        will have 100% of their data retained in the training set.
    train_pct : float, optional
        Fraction of each selected patient's simulations to allocate to training.
    rng_key : jax.random.PRNGKey, optional
        Random key for shuffling patient simulations.

    Returns
    -------
    train_data : dict
        Sliced dictionary containing training observations.
    test_data : dict
        Sliced dictionary containing test observations.
    """
    p_indices = np.asarray(data["patient_indices"])
    J = data["J"]

    # 1. Input Validations
    if not isinstance(patient_idx, (list, tuple)):
        raise TypeError("patient_idx must be a list or tuple of patient indices.")
    if len(patient_idx) == 0:
        raise ValueError("patient_idx must contain at least one patient index.")
    if any(idx < 0 or idx >= J for idx in patient_idx):
        raise ValueError(f"All patient indices must be in the range [0, {J - 1}].")
    if not 0.0 <= train_pct <= 1.0:
        raise ValueError("train_pct must be between 0 and 1.")

    train_indices_list = []
    test_indices_list = []

    # 2. Iterate over all patients to split observations
    for p in range(J):
        obs_idx = np.where(p_indices == p)[0]
        n_obs = len(obs_idx)

        if n_obs == 0:
            continue

        if p in patient_idx:
            # Shuffle patient observations independently
            if rng_key is not None:
                patient_key = jax.random.fold_in(rng_key, p)
                shuffled_idx = np.array(
                    jax.random.permutation(patient_key, jnp.asarray(obs_idx))
                )
            else:
                shuffled_idx = obs_idx

            n_train = int(np.round(n_obs * train_pct))
            train_indices_list.extend(shuffled_idx[:n_train])
            test_indices_list.extend(shuffled_idx[n_train:])
        else:
            # Patients not listed in patient_idx retain 100% of data in training
            train_indices_list.extend(obs_idx)

    train_idx = np.array(train_indices_list, dtype=np.int32)
    test_idx = np.array(test_indices_list, dtype=np.int32)

    # 3. Helper function to slice 1D patient-observation arrays
    def slice_dict(indices: np.ndarray) -> dict:
        sliced = {
            "J": J,
            "ssm_modes": data["ssm_modes"],  # Patient shape features remain intact (J, K)
        }
        
        # Copy metadata if present
        for meta_key in ["A_mean", "A_std", "V_mean", "V_std"]:
            if meta_key in data:
                sliced[meta_key] = data[meta_key]

        # Slice 1D observation vectors
        keys_to_slice = [
            "patient_indices",
            "flat_recip_atria",
            "flat_recip_ventricles",
            "flat_A_obs",
            "flat_V_obs",
        ]
        for key in keys_to_slice:
            if key in data:
                sliced[key] = data[key][indices]

        return sliced

    return slice_dict(train_idx), slice_dict(test_idx)

def hierarchical_ep_model_vi(
    data: dict = None,
    J: int = None,
    patient_indices: jnp.ndarray = None,
    ssm_modes: jnp.ndarray = None,
    flat_recip_atria: jnp.ndarray = None,
    flat_recip_ventricles: jnp.ndarray = None,
    flat_A_obs: jnp.ndarray = None,
    flat_V_obs: jnp.ndarray = None,
    max_ssm_modes: int = None,
):
    """Hierarchical VI model. `max_ssm_modes` optionally limits how many SSM
    shape modes modulate the patient coefficients (default: min(K, 3))."""
    if data is not None:
        J = data.get("J", J)
        patient_indices = data.get("patient_indices", patient_indices)
        ssm_modes = data.get("ssm_modes", ssm_modes)
        flat_recip_atria = data.get("flat_recip_atria", flat_recip_atria)
        flat_recip_ventricles = data.get("flat_recip_ventricles", flat_recip_ventricles)
        flat_A_obs = data.get("flat_A_obs", flat_A_obs)
        flat_V_obs = data.get("flat_V_obs", flat_V_obs)

    N_total = flat_recip_atria.shape[0]
    K = ssm_modes.shape[1]
    M_poly = 9

    poly_atria = expand_to_2nd_degree(flat_recip_atria)
    poly_ventricles = expand_to_2nd_degree(flat_recip_ventricles)

    # 1. POPULATION HYPERPARAMETERS
    global_baseline_mean = numpyro.sample(
        "global_baseline_mean", dist.Normal(0.0, 1.0).expand([2]).to_event(1)
    )
    # Relaxed from 0.1 -> 0.3 to match observed patient_mean_TAT SD (~0.28–0.31)
    patient_baseline_std = numpyro.sample(
        "patient_baseline_std", dist.HalfNormal(0.3).expand([2]).to_event(1)
    )

    spatial_mean_scales = jnp.array([1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    spatial_std_scales = jnp.array([0.2, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])

    global_spatial_mean = numpyro.sample(
        "global_spatial_mean",
        dist.Normal(0.0, spatial_mean_scales).expand([2, M_poly]).to_event(2),
    )
    patient_spatial_std = numpyro.sample(
        "patient_spatial_std",
        dist.HalfNormal(spatial_std_scales).expand([2, M_poly]).to_event(2),
    )

    # Normal-Gamma scale-mixture equivalent to StudentT(df=3.0, loc=0.0, scale=0.10):
    # alpha = df / 2 = 1.5, beta = (df * scale^2) / 2 = 0.015
    # Modulates 2 targets per chamber: index 0 -> patient_baseline, index 1 -> x0 (1/CV)
    K_sub = min(K, max_ssm_modes) if max_ssm_modes is not None else min(K, 3)
    ng_shape = (2, 2, K_sub)

    shape_spatial_tau = numpyro.sample(
        "shape_spatial_tau",
        dist.Gamma(concentration=1.5, rate=0.015).expand(ng_shape).to_event(3),
    )
    shape_spatial_z = numpyro.sample(
        "shape_spatial_z",
        dist.Normal(0.0, 1.0).expand(ng_shape).to_event(3),
    )
    shape_spatial_weights = numpyro.deterministic(
        "shape_spatial_weights", shape_spatial_z / jnp.sqrt(shape_spatial_tau)
    )

    mod_A = jnp.dot(ssm_modes[:, :K_sub], shape_spatial_weights[0].T)  # (J, 2): [baseline, x0]
    mod_V = jnp.dot(ssm_modes[:, :K_sub], shape_spatial_weights[1].T)  # (J, 2): [baseline, x0]

    conditional_baseline_A = global_baseline_mean[0] + mod_A[:, 0]
    conditional_baseline_V = global_baseline_mean[1] + mod_V[:, 0]

    conditional_spatial_A = (
        jnp.broadcast_to(global_spatial_mean[0], (J, M_poly))
        .at[:, 0]
        .add(mod_A[:, 1])
    )
    conditional_spatial_V = (
        jnp.broadcast_to(global_spatial_mean[1], (J, M_poly))
        .at[:, 0]
        .add(mod_V[:, 1])
    )

    # 2. PATIENT-LEVEL PARAMETERS (NON-CENTERED, PLATED)
    with numpyro.plate("patients", J):
        z_baseline_A = numpyro.sample("z_baseline_A", dist.Normal(0.0, 1.0))
        z_baseline_V = numpyro.sample("z_baseline_V", dist.Normal(0.0, 1.0))
        z_spatial_A = numpyro.sample(
            "z_spatial_A", dist.Normal(0.0, 1.0).expand([M_poly]).to_event(1)
        )
        z_spatial_V = numpyro.sample(
            "z_spatial_V", dist.Normal(0.0, 1.0).expand([M_poly]).to_event(1)
        )

    patient_baseline_A = numpyro.deterministic(
        "patient_baseline_A", conditional_baseline_A + patient_baseline_std[0] * z_baseline_A
    )
    patient_baseline_V = numpyro.deterministic(
        "patient_baseline_V", conditional_baseline_V + patient_baseline_std[1] * z_baseline_V
    )
    patient_spatial_coefs_A = numpyro.deterministic(
        "patient_spatial_coefs_A", conditional_spatial_A + patient_spatial_std[0] * z_spatial_A
    )
    patient_spatial_coefs_V = numpyro.deterministic(
        "patient_spatial_coefs_V", conditional_spatial_V + patient_spatial_std[1] * z_spatial_V
    )

    # 3. OBSERVATION NOISE
    obs_noise_std_A = numpyro.sample("obs_noise_std_A", dist.HalfNormal(0.5))
    obs_noise_std_V = numpyro.sample("obs_noise_std_V", dist.HalfNormal(0.5))

    # 4. LIKELIHOOD
    with numpyro.plate("observations", N_total):
        pred_A = patient_baseline_A[patient_indices] + jnp.sum(
            patient_spatial_coefs_A[patient_indices] * poly_atria, axis=-1
        )
        pred_V = patient_baseline_V[patient_indices] + jnp.sum(
            patient_spatial_coefs_V[patient_indices] * poly_ventricles, axis=-1
        )

        numpyro.sample("obs_A", dist.Normal(loc=pred_A, scale=obs_noise_std_A), obs=flat_A_obs)
        numpyro.sample("obs_V", dist.Normal(loc=pred_V, scale=obs_noise_std_V), obs=flat_V_obs)


def structured_hierarchical_guide(
    data: dict = None,
    J: int = None,
    patient_indices: jnp.ndarray = None,
    ssm_modes: jnp.ndarray = None,
    flat_recip_atria: jnp.ndarray = None,
    flat_recip_ventricles: jnp.ndarray = None,
    flat_A_obs: jnp.ndarray = None,
    flat_V_obs: jnp.ndarray = None,
    max_ssm_modes: int = None,
):
    if data is not None:
        J = data.get("J", J)
        ssm_modes = data.get("ssm_modes", ssm_modes)

    K_sub = min(ssm_modes.shape[1], max_ssm_modes) if max_ssm_modes is not None else min(ssm_modes.shape[1], 3)
    M_poly = 9
    ng_shape = (2, 2, K_sub)
    ng_size = math.prod(ng_shape)

    # Global latent sites in fixed block-Cholesky order
    global_specs = [
        ("global_baseline_mean", (2,), 2, constraints.real),
        ("patient_baseline_std", (2,), 2, constraints.positive),
        ("global_spatial_mean", (2, M_poly), 2 * M_poly, constraints.real),
        ("patient_spatial_std", (2, M_poly), 2 * M_poly, constraints.positive),
        ("shape_spatial_tau", ng_shape, ng_size, constraints.positive),
        ("shape_spatial_z", ng_shape, ng_size, constraints.real),
        ("obs_noise_std_A", (), 1, constraints.positive),
        ("obs_noise_std_V", (), 1, constraints.positive),
    ]
    D_g = sum(spec[2] for spec in global_specs)

    # Initialize unconstrained global locations near prior medians (tau ~ 400 -> log(400) ~ 6.0)
    spatial_std_init = jnp.log(
        0.5 * jnp.array([0.2, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    )
    u_init = jnp.concatenate([
        jnp.zeros(2),
        jnp.full(2, jnp.log(0.15)),      # matches HalfNormal(0.3)
        jnp.zeros(2 * M_poly),
        jnp.tile(spatial_std_init, 2),
        jnp.full(ng_size, jnp.log(100.0)),  # matches Gamma(1.5, 0.015)
        jnp.zeros(ng_size),
        jnp.array([jnp.log(0.1), jnp.log(0.1)]),
    ])

    loc_g = numpyro.param("loc_g", u_init)
    L_g = numpyro.param(
        "L_g",
        0.05 * jnp.eye(D_g),
        constraint=constraints.lower_cholesky,
    )

    # 1. Sample global parameters via exact block-triangular chain rule
    eps_list = []
    start = 0
    for name, shape, size, constraint in global_specs:
        end = start + size
        if start == 0:
            cond_mean = loc_g[start:end]
        else:
            eps_prev = jnp.concatenate(eps_list, axis=-1)
            cond_mean = loc_g[start:end] + jnp.einsum(
                "ij,...j->...i", L_g[start:end, :start], eps_prev
            )

        L_mm = L_g[start:end, start:end]
        bij = transforms.biject_to(constraint)

        if shape == ():
            base = dist.Normal(cond_mean[..., 0], L_mm[0, 0])
            val = numpyro.sample(name, dist.TransformedDistribution(base, bij))
            u_m = jnp.expand_dims(bij.inv(val), axis=-1)
        elif len(shape) == 1:
            base = dist.MultivariateNormal(cond_mean, scale_tril=L_mm)
            val = numpyro.sample(name, dist.TransformedDistribution(base, bij))
            u_m = bij.inv(val)
        else:
            transform = transforms.ComposeTransform(
                [transforms.ReshapeTransform(shape, (size,)), bij]
            )
            base = dist.MultivariateNormal(cond_mean, scale_tril=L_mm)
            val = numpyro.sample(name, dist.TransformedDistribution(base, transform))
            u_m = transform.inv(val)

        eps_m = jax.scipy.linalg.solve_triangular(L_mm, u_m - cond_mean, lower=True)
        eps_list.append(eps_m)
        start = end

    eps_g = jnp.concatenate(eps_list, axis=-1)  # (D_g,)

    # 2. Conditional Multivariate Normal per patient & chamber (10D: [baseline, 9 poly coefs])
    D_p = 1 + M_poly
    m_A = numpyro.param("m_A", jnp.zeros((J, D_p)))
    W_A = numpyro.param("W_A", jnp.zeros((J, D_p, D_g)))
    L_A = numpyro.param(
        "L_A",
        jnp.broadcast_to(0.2 * jnp.eye(D_p), (J, D_p, D_p)),
        constraint=constraints.lower_cholesky,
    )

    m_V = numpyro.param("m_V", jnp.zeros((J, D_p)))
    W_V = numpyro.param("W_V", jnp.zeros((J, D_p, D_g)))
    L_V = numpyro.param(
        "L_V",
        jnp.broadcast_to(0.2 * jnp.eye(D_p), (J, D_p, D_p)),
        constraint=constraints.lower_cholesky,
    )

    cond_mean_A = m_A + jnp.einsum("...d,jid->...ji", eps_g, W_A)
    cond_mean_V = m_V + jnp.einsum("...d,jid->...ji", eps_g, W_V)

    with numpyro.plate("patients", J):
        # Atria: z_baseline_A (1D) -> z_spatial_A (9D)
        z_base_A = numpyro.sample(
            "z_baseline_A", dist.Normal(cond_mean_A[..., 0], L_A[:, 0, 0])
        )
        eps_base_A = (z_base_A - cond_mean_A[..., 0]) / L_A[:, 0, 0]
        cond_spat_A = cond_mean_A[..., 1:] + L_A[:, 1:, 0] * eps_base_A[..., None]
        numpyro.sample(
            "z_spatial_A",
            dist.MultivariateNormal(cond_spat_A, scale_tril=L_A[:, 1:, 1:]),
        )

        # Ventricles: z_baseline_V (1D) -> z_spatial_V (9D)
        z_base_V = numpyro.sample(
            "z_baseline_V", dist.Normal(cond_mean_V[..., 0], L_V[:, 0, 0])
        )
        eps_base_V = (z_base_V - cond_mean_V[..., 0]) / L_V[:, 0, 0]
        cond_spat_V = cond_mean_V[..., 1:] + L_V[:, 1:, 0] * eps_base_V[..., None]
        numpyro.sample(
            "z_spatial_V",
            dist.MultivariateNormal(cond_spat_V, scale_tril=L_V[:, 1:, 1:]),
        )


def fit_calibrated_vi(data: dict, num_steps: int = 20_000, lr: float = 2e-3, seed: int = 0,
                      max_ssm_modes: int | None = None):
    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=num_steps, alpha=0.02)
    optimizer = optax.chain(optax.clip_by_global_norm(20.0), optax.adam(schedule))

    model_fn = partial(hierarchical_ep_model_vi, max_ssm_modes=max_ssm_modes)
    guide_fn = partial(structured_hierarchical_guide, max_ssm_modes=max_ssm_modes)

    svi = SVI(
        model_fn,
        guide_fn,
        optimizer,
        loss=Trace_ELBO(num_particles=4),
    )

    rng_key = jax.random.PRNGKey(seed)
    svi_result = svi.run(rng_key, num_steps, data=data)

    # Posterior draws include partially-pooled patient_baseline_* & patient_spatial_coefs_*
    predictive = Predictive(
        model_fn,
        guide=guide_fn,
        params=svi_result.params,
        num_samples=1000,
    )
    posterior_samples = predictive(jax.random.PRNGKey(seed + 1), data=data)
    return svi_result, posterior_samples

def get_all_posterior_samples(
    svi_result,
    data: dict,
    num_samples: int = 1000,
    seed: int = 0,
    max_ssm_modes: int | None = None,
) -> dict:
    """Draws all latent guide sites AND deterministic model sites."""
    model_fn = partial(hierarchical_ep_model_vi, max_ssm_modes=max_ssm_modes)
    guide_fn = partial(structured_hierarchical_guide, max_ssm_modes=max_ssm_modes)

    guide_pred = Predictive(
        guide_fn,
        params=svi_result.params,
        num_samples=num_samples,
    )
    guide_samples = guide_pred(jax.random.PRNGKey(seed + 10_000), data=data)

    model_pred = Predictive(
        model_fn,
        posterior_samples=guide_samples,
    )
    model_samples = model_pred(jax.random.PRNGKey(seed + 20_000), data=data)

    return {**guide_samples, **model_samples}


def fit_or_load_full_cohort(
    inputs: dict,
    num_steps: int = 10_000,
    lr: float = 2e-3,
    num_samples: int = 1000,
    seed: int = 1,
    ckpt_path: str | Path = "full_cohort_samples.pkl",
    max_ssm_modes: int | None = None,
) -> dict:
    """
    Fits the full-cohort hierarchical VI model (or loads it from `ckpt_path`)
    and returns every posterior sample site as NumPy arrays for compact
    pickling. Used by the interpretability figures (SSM shape weights and
    variance decomposition).
    """
    ckpt = Path(ckpt_path)
    if ckpt.exists():
        return pickle.loads(ckpt.read_bytes())

    svi_res, _ = fit_calibrated_vi(
        inputs, num_steps=num_steps, lr=lr, seed=seed, max_ssm_modes=max_ssm_modes)
    samples = get_all_posterior_samples(
        svi_res, inputs, num_samples=num_samples, seed=seed, max_ssm_modes=max_ssm_modes)

    # Convert to NumPy for compact pickling
    samples_np = {k: np.asarray(v) for k, v in samples.items()}
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(pickle.dumps(samples_np))
    return samples_np

def expand_to_2nd_degree(x: jnp.ndarray) -> jnp.ndarray:
    """Expands standardized 3-feature tensor into 9 near-orthogonal polynomial terms."""
    x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
    return jnp.stack([
        x0, x1, x2,                               # Linear (mean 0)
        x0**2 - 1.0, x1**2 - 1.0, x2**2 - 1.0,    # Centered squared (mean ~0)
        x0 * x1, x0 * x2, x1 * x2                 # Interactions (mean ~0)
    ], axis=-1)



def evaluate_test_fit(
    samples: dict,
    test_data: dict,
    unseen_patients: bool = False,
    seed: int = 42,
) -> dict:
    """
    Evaluates posterior predictive accuracy (R^2, RMSE, 90% interval coverage)
    on held-out test data for Atria and Ventricles. No plotting -- figures are
    produced by ``plotting.plot_test_diagnostics`` from the metrics dict below.

    Updated for [baseline, x0] SSM shape modulation:
      - shape_spatial_weights[:, chamber, 0, :] modulates patient_baseline
      - shape_spatial_weights[:, chamber, 1, :] modulates spatial coef 0 (1/CV)

    Args:
        samples: Posterior dictionary containing `patient_baseline_A/V`,
                 `patient_spatial_coefs_A/V`, and `obs_noise_std_A/V`
                 (plus global/shape parameters if `unseen_patients=True`).
        test_data: Dict with `patient_indices`, `flat_recip_atria`,
                   `flat_recip_ventricles`, `flat_A_obs`, `flat_V_obs`
                   (and `ssm_modes` if `unseen_patients=True`).
        unseen_patients: Set True if `test_data["patient_indices"]` indexes new
                         patients not seen during SVI training.
        seed: PRNG seed for posterior predictive observation noise draws.

    Returns:
        metrics: {"atria": res_A, "ventricles": res_V}, each containing R^2, RMSE,
                 90% PPI coverage, per-patient R^2, and predictive means/intervals.
    """
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)

    idx = test_data["patient_indices"]
    y_true_A = test_data["flat_A_obs"]
    y_true_V = test_data["flat_V_obs"]

    poly_A = expand_to_2nd_degree(test_data["flat_recip_atria"])
    poly_V = expand_to_2nd_degree(test_data["flat_recip_ventricles"])

    S = samples["obs_noise_std_A"].shape[0]
    M_poly = poly_A.shape[-1]

    # 1. Compute posterior mean predictions mu_A, mu_V of shape (S, N_test)
    if not unseen_patients:
        base_A = samples["patient_baseline_A"][:, idx]
        base_V = samples["patient_baseline_V"][:, idx]
        coefs_A = samples["patient_spatial_coefs_A"][:, idx, :]
        coefs_V = samples["patient_spatial_coefs_V"][:, idx, :]
    else:
        ssm_modes = test_data["ssm_modes"]
        J_test = ssm_modes.shape[0]
        K_sub = samples["shape_spatial_weights"].shape[-1]

        # Index 0 -> baseline modulation, index 1 -> x0 (1/CV) modulation
        mod_A = jnp.einsum("jk,slk->sjl", ssm_modes[:, :K_sub], samples["shape_spatial_weights"][:, 0])
        mod_V = jnp.einsum("jk,slk->sjl", ssm_modes[:, :K_sub], samples["shape_spatial_weights"][:, 1])

        cond_base_A = samples["global_baseline_mean"][:, 0:1] + mod_A[:, :, 0]
        cond_base_V = samples["global_baseline_mean"][:, 1:2] + mod_V[:, :, 0]

        cond_spat_A = (
            jnp.broadcast_to(samples["global_spatial_mean"][:, 0:1, :], (S, J_test, M_poly))
            .at[:, :, 0]
            .add(mod_A[:, :, 1])
        )
        cond_spat_V = (
            jnp.broadcast_to(samples["global_spatial_mean"][:, 1:2, :], (S, J_test, M_poly))
            .at[:, :, 0]
            .add(mod_V[:, :, 1])
        )

        z_keys = jax.random.split(k1, 4)
        p_base_A = cond_base_A + samples["patient_baseline_std"][:, 0:1] * jax.random.normal(
            z_keys[0], (S, J_test)
        )
        p_base_V = cond_base_V + samples["patient_baseline_std"][:, 1:2] * jax.random.normal(
            z_keys[1], (S, J_test)
        )
        p_coefs_A = cond_spat_A + samples["patient_spatial_std"][:, 0:1, :] * jax.random.normal(
            z_keys[2], (S, J_test, M_poly)
        )
        p_coefs_V = cond_spat_V + samples["patient_spatial_std"][:, 1:2, :] * jax.random.normal(
            z_keys[3], (S, J_test, M_poly)
        )

        base_A, base_V = p_base_A[:, idx], p_base_V[:, idx]
        coefs_A, coefs_V = p_coefs_A[:, idx, :], p_coefs_V[:, idx, :]

    mu_A = base_A + jnp.sum(coefs_A * poly_A[None, :, :], axis=-1)
    mu_V = base_V + jnp.sum(coefs_V * poly_V[None, :, :], axis=-1)

    # 2. Sample full posterior predictive distribution (epistemic + observation noise)
    y_rep_A = mu_A + samples["obs_noise_std_A"][:, None] * jax.random.normal(k2, mu_A.shape)
    y_rep_V = mu_V + samples["obs_noise_std_V"][:, None] * jax.random.normal(k3, mu_V.shape)

    def _compute_metrics(y_true, mu_draws, y_rep_draws, patient_ids):
        y_pred = jnp.mean(mu_draws, axis=0)
        y_sd = jnp.std(y_rep_draws, axis=0)
        q05, q95 = jnp.percentile(y_rep_draws, jnp.array([5.0, 95.0]), axis=0)

        ss_res = jnp.sum((y_true - y_pred) ** 2)
        ss_tot = jnp.sum((y_true - jnp.mean(y_true)) ** 2)
        r2 = float(1.0 - ss_res / ss_tot)
        rmse = float(jnp.sqrt(jnp.mean((y_true - y_pred) ** 2)))
        cov90 = float(jnp.mean((y_true >= q05) & (y_true <= q95)))
        z_resid = (y_true - y_pred) / jnp.maximum(y_sd, 1e-8)

        # Per-patient R^2 (for patients with >= 3 test points)
        y_true_np = np.asarray(y_true)
        y_pred_np = np.asarray(y_pred)
        pids_np = np.asarray(patient_ids)
        patient_r2 = {}
        for p in np.unique(pids_np):
            mask = pids_np == p
            if mask.sum() >= 3 and np.var(y_true_np[mask]) > 1e-10:
                p_ss_res = np.sum((y_true_np[mask] - y_pred_np[mask]) ** 2)
                p_ss_tot = np.sum((y_true_np[mask] - np.mean(y_true_np[mask])) ** 2)
                patient_r2[int(p)] = float(1.0 - p_ss_res / p_ss_tot)

        return {
            "r2": r2,
            "rmse": rmse,
            "coverage_90": cov90,
            "median_patient_r2": float(np.median(list(patient_r2.values()))) if patient_r2 else np.nan,
            "patient_r2": patient_r2,
            "y_pred": np.asarray(y_pred),
            "q05": np.asarray(q05),
            "q95": np.asarray(q95),
            "z_resid": np.asarray(z_resid),
        }

    res_A = _compute_metrics(y_true_A, mu_A, y_rep_A, idx)
    res_V = _compute_metrics(y_true_V, mu_V, y_rep_V, idx)

    print(
        f"Atria     | R² = {res_A['r2']:.4f} (Median Patient R² = {res_A['median_patient_r2']:.4f}) "
        f"| RMSE = {res_A['rmse']:.4f} | 90% PPI Coverage = {res_A['coverage_90']*100:.1f}%"
    )
    print(
        f"Ventricles| R² = {res_V['r2']:.4f} (Median Patient R² = {res_V['median_patient_r2']:.4f}) "
        f"| RMSE = {res_V['rmse']:.4f} | 90% PPI Coverage = {res_V['coverage_90']*100:.1f}%"
    )

    return {"atria": res_A, "ventricles": res_V}


def compute_unseen_posterior_r2_draws(
    samples: dict,
    test_data: dict,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    idx = test_data["patient_indices"]
    y_true_A = test_data["flat_A_obs"]
    y_true_V = test_data["flat_V_obs"]

    poly_A = expand_to_2nd_degree(test_data["flat_recip_atria"])
    poly_V = expand_to_2nd_degree(test_data["flat_recip_ventricles"])

    S = samples["obs_noise_std_A"].shape[0]
    M_poly = poly_A.shape[-1]
    ssm_modes = test_data["ssm_modes"]
    J = ssm_modes.shape[0]
    K_sub = samples["shape_spatial_weights"].shape[-1]

    # Index 0 -> baseline modulation, index 1 -> x0 (1/CV) modulation
    mod_A = jnp.einsum("jk,slk->sjl", ssm_modes[:, :K_sub], samples["shape_spatial_weights"][:, 0])
    mod_V = jnp.einsum("jk,slk->sjl", ssm_modes[:, :K_sub], samples["shape_spatial_weights"][:, 1])

    cond_base_A = samples["global_baseline_mean"][:, 0:1] + mod_A[:, :, 0]
    cond_base_V = samples["global_baseline_mean"][:, 1:2] + mod_V[:, :, 0]

    cond_spat_A = (
        jnp.broadcast_to(samples["global_spatial_mean"][:, 0:1, :], (S, J, M_poly))
        .at[:, :, 0]
        .add(mod_A[:, :, 1])
    )
    cond_spat_V = (
        jnp.broadcast_to(samples["global_spatial_mean"][:, 1:2, :], (S, J, M_poly))
        .at[:, :, 0]
        .add(mod_V[:, :, 1])
    )

    z_keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    p_base_A = cond_base_A + samples["patient_baseline_std"][:, 0:1] * jax.random.normal(z_keys[0], (S, J))
    p_base_V = cond_base_V + samples["patient_baseline_std"][:, 1:2] * jax.random.normal(z_keys[1], (S, J))
    p_coefs_A = cond_spat_A + samples["patient_spatial_std"][:, 0:1, :] * jax.random.normal(z_keys[2], (S, J, M_poly))
    p_coefs_V = cond_spat_V + samples["patient_spatial_std"][:, 1:2, :] * jax.random.normal(z_keys[3], (S, J, M_poly))

    mu_A = p_base_A[:, idx] + jnp.sum(p_coefs_A[:, idx, :] * poly_A[None, :, :], axis=-1)
    mu_V = p_base_V[:, idx] + jnp.sum(p_coefs_V[:, idx, :] * poly_V[None, :, :], axis=-1)

    ss_tot_A = jnp.sum((y_true_A - jnp.mean(y_true_A)) ** 2)
    ss_tot_V = jnp.sum((y_true_V - jnp.mean(y_true_V)) ** 2)

    r2_A_draws = 1.0 - jnp.sum((y_true_A[None, :] - mu_A) ** 2, axis=1) / ss_tot_A
    r2_V_draws = 1.0 - jnp.sum((y_true_V[None, :] - mu_V) ** 2, axis=1) / ss_tot_V

    return np.asarray(r2_A_draws), np.asarray(r2_V_draws)


def sample_unseen_posterior_predictive(
    samples: dict,
    test_data: dict,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draws posterior predictive means and predictive replicates for rows
    whose patient did not contribute observations to training (zero-shot).

    Uses the trained marginal patient parameters (the hierarchical prior has
    already been conditioned on the other patients), matching the
    ``unseen_patients=False`` path of ``evaluate_test_fit`` but returning the
    raw ``(mu, y_rep)`` arrays for plotting rather than aggregate metrics.

    Returns:
        (mu_A, y_rep_A, mu_V, y_rep_V), each of shape (S, N_test).
    """
    k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 2)
    idx = test_data["patient_indices"]
    poly_A = expand_to_2nd_degree(test_data["flat_recip_atria"])
    poly_V = expand_to_2nd_degree(test_data["flat_recip_ventricles"])

    mu_A = samples["patient_baseline_A"][:, idx] + jnp.sum(
        samples["patient_spatial_coefs_A"][:, idx, :] * poly_A[None, :, :], axis=-1
    )
    mu_V = samples["patient_baseline_V"][:, idx] + jnp.sum(
        samples["patient_spatial_coefs_V"][:, idx, :] * poly_V[None, :, :], axis=-1
    )

    y_rep_A = np.asarray(
        mu_A + samples["obs_noise_std_A"][:, None] * jax.random.normal(k2, mu_A.shape)
    )
    y_rep_V = np.asarray(
        mu_V + samples["obs_noise_std_V"][:, None] * jax.random.normal(k3, mu_V.shape)
    )
    return np.asarray(mu_A), y_rep_A, np.asarray(mu_V), y_rep_V
def slice_inputs_by_indices(data: dict, indices: np.ndarray) -> dict:
    """Slices long-format arrays while preserving J, ssm_modes, and scaling metadata."""
    sliced = {"J": data["J"], "ssm_modes": data["ssm_modes"]}
    for k in ("A_mean", "A_std", "V_mean", "V_std"):
        if k in data:
            sliced[k] = data[k]
    for k in (
        "patient_indices",
        "flat_recip_atria",
        "flat_recip_ventricles",
        "flat_A_obs",
        "flat_V_obs",
    ):
        if k in data:
            sliced[k] = data[k][indices]
    return sliced


def run_zero_shot_lopo_experiment(
    inputs: dict,
    total_train_points: list[int] = (90, 180, 360, 540, 720),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    num_steps: int = 10_000,
    lr: float = 2e-3,
    num_samples: int = 1000,
    test_size_per_mesh: int | None = 36,
    ckpt_path: str = "zero_shot_lopo_results.pkl",
) -> dict:
    """
    Zero-shot leave-one-patient-out scaling experiment for the Hierarchical VI model:
      - Leaves out each of the J=19 meshes in turn.
      - Draws `total_train_points` training simulations evenly across the 18 left-in
        meshes (from each mesh's training pool, excluding its final `test_size_per_mesh`
        simulations to match the paper's 144/36 split; pass `None` to use all 180).
      - Evaluates zero-shot on the held-out mesh's test set across `seeds` and
        `num_samples` posterior draws.
      - Checkpoints after every (total_train_points, target_patient) pair.
    """
    J = inputs["J"]
    n_source = J - 1
    p_indices = np.asarray(inputs["patient_indices"])

    # Precompute fixed train-pool vs. test indices per patient
    train_pool_by_p = {}
    test_idx_by_p = {}
    for p in range(J):
        obs_idx = np.where(p_indices == p)[0]
        if test_size_per_mesh is None:
            train_pool_by_p[p] = obs_idx
            test_idx_by_p[p] = obs_idx
        else:
            if len(obs_idx) <= test_size_per_mesh:
                raise ValueError(f"Patient {p} has {len(obs_idx)} obs <= test_size_per_mesh.")
            train_pool_by_p[p] = obs_idx[:-test_size_per_mesh]
            test_idx_by_p[p] = obs_idx[-test_size_per_mesh:]

    ckpt = Path(ckpt_path)
    all_results = pickle.loads(ckpt.read_bytes()) if ckpt.exists() else {}

    for n_total in total_train_points:
        all_results.setdefault(n_total, {})
        base_per_p, rem = divmod(int(n_total), n_source)

        for target_p in range(J):
            if target_p in all_results[n_total]:
                continue  # resume from checkpoint

            source_patients = [q for q in range(J) if q != target_p]
            test_data = slice_inputs_by_indices(inputs, test_idx_by_p[target_p])

            r2_A_runs, r2_V_runs = [], []

            for seed in seeds:
                rng = np.random.default_rng(seed * 1000 + target_p)
                # Distribute any remainder evenly across randomly chosen source meshes
                extra = set(rng.choice(source_patients, size=rem, replace=False)) if rem else set()

                train_idx_parts = []
                for q in source_patients:
                    n_q = base_per_p + (1 if q in extra else 0)
                    pool = train_pool_by_p[q]
                    if n_q > len(pool):
                        raise ValueError(
                            f"Requested {n_q} train points from patient {q}, pool only has {len(pool)}."
                        )
                    train_idx_parts.append(rng.choice(pool, size=n_q, replace=False))

                train_idx = np.concatenate(train_idx_parts).astype(np.int32)
                train_data = slice_inputs_by_indices(inputs, train_idx)

                svi_result, _ = fit_calibrated_vi(
                    data=train_data,
                    num_steps=num_steps,
                    lr=lr,
                    seed=seed,
                )
                samples = get_all_posterior_samples(
                    svi_result,
                    data=train_data,
                    num_samples=num_samples,
                    seed=seed + 1,
                )

                r2_A_draws, r2_V_draws = compute_unseen_posterior_r2_draws(
                    samples, test_data, seed=seed + 100 + target_p
                )
                r2_A_runs.append(r2_A_draws)
                r2_V_runs.append(r2_V_draws)

            r2_A_pooled = np.concatenate(r2_A_runs)  # shape: (n_seeds * S,)
            r2_V_pooled = np.concatenate(r2_V_runs)

            all_results[n_total][target_p] = {
                "A_mean": float(np.mean(r2_A_pooled)),
                "A_std": float(np.std(r2_A_pooled)),
                "V_mean": float(np.mean(r2_V_pooled)),
                "V_std": float(np.std(r2_V_pooled)),
            }

            ckpt.write_bytes(pickle.dumps(all_results))

            res = all_results[n_total][target_p]
            print(
                f"N_train={n_total:4d} ({n_total/n_source:.1f}/mesh) | left-out={target_p:2d} | "
                f"A_TAT R²={res['A_mean']:.4f} ± {res['A_std']:.4f} | "
                f"V_TAT R²={res['V_mean']:.4f} ± {res['V_std']:.4f}"
            )

    return all_results




def aggregate_zero_shot_results(
    zero_shot_raw: dict,
    total_train_points: list[int] = None,
    std_mode: str = "mean_of_stds",
) -> dict:
    """
    Aggregates 19-fold LOPO results into a single dict for plotting.

    std_mode:
      - "mean_of_stds": average ±1 SD over repeated training samples & posterior draws
                        (matches the zero-shot figure caption wording).
      - "pooled": total SD combining within-patient (seed + posterior) and
                  between-patient variance via Law of Total Variance.
      - "between_patients": SD of per-patient mean R^2 across the 19 meshes.
    """
    levels = sorted(zero_shot_raw.keys()) if total_train_points is None else list(total_train_points)
    out = {"train_points": np.asarray(levels), "A_mean": [], "A_std": [], "V_mean": [], "V_std": []}

    for n_total in levels:
        patients = sorted(zero_shot_raw[n_total].keys())
        for prefix in ("A", "V"):
            means = np.array([zero_shot_raw[n_total][p][f"{prefix}_mean"] for p in patients])
            stds = np.array([zero_shot_raw[n_total][p][f"{prefix}_std"] for p in patients])

            out[f"{prefix}_mean"].append(np.mean(means))
            if std_mode == "mean_of_stds":
                out[f"{prefix}_std"].append(np.mean(stds))
            elif std_mode == "pooled":
                out[f"{prefix}_std"].append(np.sqrt(np.mean(stds**2) + np.var(means)))
            elif std_mode == "between_patients":
                out[f"{prefix}_std"].append(np.std(means, ddof=1))
            else:
                raise ValueError("Invalid std_mode.")

    for k in ("A_mean", "A_std", "V_mean", "V_std"):
        out[k] = np.asarray(out[k])
    return out


def compute_posterior_r2_draws(posterior_samples: dict, test_data: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes R^2 on test_data for every posterior draw (shape: (num_samples,))
    for both Atria (A_TAT) and Ventricles (V_TAT).
    """
    idx = test_data["patient_indices"]
    y_true_A = test_data["flat_A_obs"]
    y_true_V = test_data["flat_V_obs"]

    poly_A = expand_to_2nd_degree(test_data["flat_recip_atria"])
    poly_V = expand_to_2nd_degree(test_data["flat_recip_ventricles"])

    # Posterior mean function draws: shape (S, N_test)
    mu_A = posterior_samples["patient_baseline_A"][:, idx] + jnp.sum(
        posterior_samples["patient_spatial_coefs_A"][:, idx, :] * poly_A[None, :, :],
        axis=-1,
    )
    mu_V = posterior_samples["patient_baseline_V"][:, idx] + jnp.sum(
        posterior_samples["patient_spatial_coefs_V"][:, idx, :] * poly_V[None, :, :],
        axis=-1,
    )

    ss_res_A = jnp.sum((y_true_A[None, :] - mu_A) ** 2, axis=-1)
    ss_tot_A = jnp.sum((y_true_A - jnp.mean(y_true_A)) ** 2)
    r2_A = 1.0 - ss_res_A / ss_tot_A

    ss_res_V = jnp.sum((y_true_V[None, :] - mu_V) ** 2, axis=-1)
    ss_tot_V = jnp.sum((y_true_V - jnp.mean(y_true_V)) ** 2)
    r2_V = 1.0 - ss_res_V / ss_tot_V

    return np.asarray(r2_A), np.asarray(r2_V)

def run_learning_curve_experiment(
    inputs: dict,
    source_patient: list = None,
    target_patient: int = 18,
    train_points: np.ndarray = np.array([1, 2, 5, 10, 20, 40, 60]),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    num_steps: int = 10_000,
    train_pct: float = 40 / 180,  # 40 of each source mesh's 180 sims -> N_train = 720
    lr: float = 2e-3,
) -> dict:
    """
    Sweeps target-patient training set sizes while retaining `train_pct` of each
    patient in `source_patient` (dropping all other non-target patients) and
    evaluating on the remaining target-patient observations.
    """
    J = inputs["J"]
    if not 0 <= target_patient < J:
        raise ValueError(f"target_patient must be in [0, {J - 1}], got {target_patient}.")

    if source_patient is None:
        source_patient = [p for p in range(J) if p != target_patient]
    else:
        source_patient = list(dict.fromkeys(source_patient))  # deduplicate, preserve order

    if target_patient in source_patient:
        raise ValueError(f"target_patient ({target_patient}) cannot also be in source_patient.")
    if any(p < 0 or p >= J for p in source_patient):
        raise ValueError(f"All source_patient indices must be in [0, {J - 1}].")

    p_indices = np.asarray(inputs["patient_indices"])
    n_obs_target = int(np.sum(p_indices == target_patient))
    if n_obs_target == 0:
        raise ValueError(f"No observations found for target_patient={target_patient}.")

    train_points = np.asarray(train_points)
    if np.any((train_points < 0) | (train_points >= n_obs_target)):
        raise ValueError(f"All train_points must be in [0, {n_obs_target - 1}].")

    source_train_pct = float(train_pct)

    # Step 0: Drop any patients that are neither source nor target
    excluded_patients = [
        p for p in range(J) if p not in source_patient and p != target_patient
    ]
    if excluded_patients:
        active_inputs, _ = split_long_format_data(
            inputs,
            patient_idx=excluded_patients,
            train_pct=0.0,
            rng_key=None,
        )
    else:
        active_inputs = inputs

    results = {
        "train_points": train_points,
        "A_mean": [],
        "A_std": [],
        "V_mean": [],
        "V_std": [],
    }

    for n_train in train_points:
        target_train_pct = float(n_train) / float(n_obs_target)
        r2_A_runs, r2_V_runs = [], []

        for seed in seeds:
            key_source = jax.random.PRNGKey(seed)

            # Step 1: Subsample selected source patients (skip if 0 source patients)
            if source_patient:
                train_1, _ = split_long_format_data(
                    active_inputs,
                    patient_idx=source_patient,
                    train_pct=source_train_pct,
                    rng_key=key_source,
                )
            else:
                train_1 = active_inputs

            # Step 2: Split target_patient -> first `n_train` points to train_data,
            # final `(n_obs_target - n_train)` points to test_data.
            train_data, test_data = split_long_format_data(
                train_1,
                patient_idx=[target_patient],
                train_pct=target_train_pct,
                rng_key=None,
            )

            _, posterior_samples = fit_calibrated_vi(
                data=train_data,
                num_steps=num_steps,
                lr=lr,
                seed=seed,
            )

            r2_A_draws, r2_V_draws = compute_posterior_r2_draws(posterior_samples, test_data)
            r2_A_runs.append(r2_A_draws)
            r2_V_runs.append(r2_V_draws)

        # Pool across repeated seeds and posterior samples: shape (n_seeds * S,)
        r2_A_pooled = np.concatenate(r2_A_runs)
        r2_V_pooled = np.concatenate(r2_V_runs)

        results["A_mean"].append(np.mean(r2_A_pooled))
        results["A_std"].append(np.std(r2_A_pooled))
        results["V_mean"].append(np.mean(r2_V_pooled))
        results["V_std"].append(np.std(r2_V_pooled))

        print(
            f"n_train={n_train:2d} | "
            f"A_TAT R² = {results['A_mean'][-1]:.4f} ± {results['A_std'][-1]:.4f} | "
            f"V_TAT R² = {results['V_mean'][-1]:.4f} ± {results['V_std'][-1]:.4f}"
        )

    for key in ["A_mean", "A_std", "V_mean", "V_std"]:
        results[key] = np.asarray(results[key])

    return results

def aggregate_results(
    results: list[dict],
    std_mode: str = "mean_of_stds",
) -> dict:
    """
    Aggregates a list of `run_learning_curve_experiment` dicts into a single
    result dict compatible with ``plotting.plot_few_shot_adaptation_curves``.

    Parameters
    ----------
    results : list[dict]
        List of dicts returned by `run_learning_curve_experiment`.
    std_mode : {"mean_of_stds", "between_patients", "pooled"}
        - "mean_of_stds": simple average of per-patient SDs (within-patient SD).
        - "between_patients": SD of the per-patient means across patients.
        - "pooled": exact total SD across all patients & posterior draws
          via the Law of Total Variance: sqrt(mean(std_i^2) + var(mean_i)).
    """
    if not results:
        raise ValueError("`results` is empty.")

    train_points = np.asarray(results[0]["train_points"])
    for idx, res in enumerate(results[1:], start=1):
        if not np.array_equal(np.asarray(res["train_points"]), train_points):
            raise ValueError(f"Mismatched `train_points` at index {idx}.")

    def _combine(mean_key: str, std_key: str) -> tuple[np.ndarray, np.ndarray]:
        means = np.stack([np.asarray(r[mean_key], dtype=float) for r in results], axis=0)
        stds = np.stack([np.asarray(r[std_key], dtype=float) for r in results], axis=0)

        avg_mean = np.mean(means, axis=0)

        if std_mode == "mean_of_stds":
            agg_std = np.mean(stds, axis=0)
        elif std_mode == "between_patients":
            agg_std = np.std(means, axis=0, ddof=1)
        elif std_mode == "pooled":
            # Exact pooled SD assuming equal posterior draws per patient
            agg_std = np.sqrt(np.mean(stds**2, axis=0) + np.var(means, axis=0))
        else:
            raise ValueError(
                "`std_mode` must be 'mean_of_stds', 'between_patients', or 'pooled'."
            )

        return avg_mean, agg_std

    A_mean, A_std = _combine("A_mean", "A_std")
    V_mean, V_std = _combine("V_mean", "V_std")

    return {
        "train_points": train_points,
        "A_mean": A_mean,
        "A_std": A_std,
        "V_mean": V_mean,
        "V_std": V_std,
    }

def run_outlier_adaptation(
    inputs: dict,
    target_p: int = 0,
    n_target_list: tuple[int, ...] = (0, 2, 5, 20),
    n_source_per_mesh: int = 10,
    test_size: int = 36,
    num_steps: int = 10_000,
    lr: float = 2e-3,
    num_samples: int = 1000,
    seed: int = 1,
    ckpt_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Few-shot adaptation of a single (outlier) target patient.

    Fits the hierarchical VI model on a fixed pool of ``n_source_per_mesh``
    observations from every other patient, optionally adding the first
    ``n_tgt`` observations of the target patient, and evaluates the posterior
    predictive on the last ``test_size`` target rows. Resumable via a pickle
    checkpoint: completed ``n_tgt`` runs are skipped on rerun unless the
    settings (``meta``) changed.

    Args:
        inputs: model inputs from ``prepare_model_inputs``.
        target_p: patient index to adapt to.
        n_target_list: target training sizes to evaluate (0 = zero-shot).
        n_source_per_mesh: source observations drawn per other patient.
        test_size: number of held-out target rows used for evaluation.
        num_steps/lr/num_samples/seed: VI fitting and sampling settings.
        ckpt_path: checkpoint pickle path; defaults to
            ``results/outlier_adaptation_p{target_p}.pkl``.
        overwrite: recompute even when a matching checkpoint exists.

    Returns:
        dict with ``"meta"``, ``"y_true"`` ({"A", "V"}) and ``"runs"``
        (per ``n_tgt``: {"A"/"V": y_pred, q05, q95, r2, rmse, cov90}) -- the
        format consumed by ``plotting.plot_outlier_adaptation``.
    """
    if ckpt_path is None:
        ckpt_path = (
            Path(__file__).resolve().parent
            / "results"
            / f"outlier_adaptation_p{target_p}.pkl"
        )
    ckpt = Path(ckpt_path)

    meta = {
        "target_p": target_p,
        "n_source_per_mesh": n_source_per_mesh,
        "test_size": test_size,
        "num_steps": num_steps,
        "lr": lr,
        "num_samples": num_samples,
        "seed": seed,
    }

    if ckpt.exists() and not overwrite:
        data = pickle.loads(ckpt.read_bytes())
        if data.get("meta") != meta:
            raise ValueError(
                f"Cached file {ckpt} was created with different settings: "
                f"{data.get('meta')} != {meta}. Use a new ckpt_path or overwrite=True."
            )
    else:
        data = {"meta": meta, "y_true": {}, "runs": {}}

    J = inputs["J"]
    p_indices = np.asarray(inputs["patient_indices"])
    source_patients = [q for q in range(J) if q != target_p]

    target_all = np.where(p_indices == target_p)[0]
    if len(target_all) <= test_size:
        raise ValueError(
            f"Patient {target_p} has {len(target_all)} rows; need > test_size={test_size}."
        )

    test_idx = target_all[-test_size:]
    target_pool = target_all[:-test_size]
    if len(target_pool) < max(n_target_list):
        raise ValueError(
            f"target_pool has {len(target_pool)} points, "
            f"fewer than max(n_target_list)={max(n_target_list)}."
        )

    rng = np.random.default_rng(seed * 1000 + target_p)
    source_chunks = []
    for q in source_patients:
        pool_q = np.where(p_indices == q)[0][:-test_size]
        if len(pool_q) < n_source_per_mesh:
            raise ValueError(
                f"Source patient {q} has {len(pool_q)} pool points; "
                f"need {n_source_per_mesh}."
            )
        source_chunks.append(rng.choice(pool_q, size=n_source_per_mesh, replace=False))
    source_idx = np.concatenate(source_chunks)
    nested_target_order = rng.permutation(target_pool)
    test_data = slice_inputs_by_indices(inputs, test_idx)
    poly_A = expand_to_2nd_degree(test_data["flat_recip_atria"])
    poly_V = expand_to_2nd_degree(test_data["flat_recip_ventricles"])
    y_true_A = np.asarray(test_data["flat_A_obs"])
    y_true_V = np.asarray(test_data["flat_V_obs"])
    data["y_true"] = {"A": y_true_A, "V": y_true_V}

    def _pack(y_t, mu, y_rep):
        y_p = np.mean(mu, axis=0)
        q05, q95 = np.percentile(y_rep, [5.0, 95.0], axis=0)
        mse = float(np.mean((y_t - y_p) ** 2))
        r2 = float(1.0 - np.sum((y_t - y_p) ** 2) / np.sum((y_t - np.mean(y_t)) ** 2))
        cov90 = float(np.mean((y_t >= q05) & (y_t <= q95)))
        return {
            "y_pred": y_p,
            "q05": q05,
            "q95": q95,
            "r2": r2,
            "rmse": float(np.sqrt(mse)),
            "cov90": cov90,
        }

    ckpt.parent.mkdir(parents=True, exist_ok=True)
    for n_tgt in n_target_list:
        if n_tgt in data["runs"]:
            continue

        if n_tgt == 0:
            train_idx = source_idx.astype(np.int32)
        else:
            train_idx = np.concatenate(
                [source_idx, nested_target_order[:n_tgt]]
            ).astype(np.int32)

        train_data = slice_inputs_by_indices(inputs, train_idx)
        svi_res, _ = fit_calibrated_vi(train_data, num_steps=num_steps, lr=lr, seed=seed)
        samples = get_all_posterior_samples(
            svi_res, train_data, num_samples=num_samples, seed=seed + 1
        )

        if n_tgt == 0:
            mu_A, y_rep_A, mu_V, y_rep_V = sample_unseen_posterior_predictive(
                samples, test_data, seed=seed + 200
            )
        else:
            kA, kV = jax.random.split(jax.random.PRNGKey(seed + 200 + n_tgt))
            mu_A = (
                samples["patient_baseline_A"][:, target_p : target_p + 1]
                + jnp.einsum(
                    "sm,nm->sn", samples["patient_spatial_coefs_A"][:, target_p, :], poly_A
                )
            )
            mu_V = (
                samples["patient_baseline_V"][:, target_p : target_p + 1]
                + jnp.einsum(
                    "sm,nm->sn", samples["patient_spatial_coefs_V"][:, target_p, :], poly_V
                )
            )
            y_rep_A = np.asarray(
                mu_A + samples["obs_noise_std_A"][:, None] * jax.random.normal(kA, mu_A.shape)
            )
            y_rep_V = np.asarray(
                mu_V + samples["obs_noise_std_V"][:, None] * jax.random.normal(kV, mu_V.shape)
            )
            mu_A, mu_V = np.asarray(mu_A), np.asarray(mu_V)

        data["runs"][n_tgt] = {
            "A": _pack(y_true_A, mu_A, y_rep_A),
            "V": _pack(y_true_V, mu_V, y_rep_V),
        }
        ckpt.write_bytes(pickle.dumps(data))

    return data
