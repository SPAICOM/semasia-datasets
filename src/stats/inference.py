"""Minimal inference for the matched-pair analysis of the pretraining conditions.

Each condition is a set of matched pairs (control model, treatment model) evaluated on
several datasets. For a metric y, a pair p on dataset s gives the difference

    d_{p,s} = y_{treatment,s} - y_{control,s}

and the effect of the condition on dataset s is the mean difference

    beta_s = mean_p d_{p,s}.

The pooled effect is the mean over the datasets of the pair-level differences
(``mean_s d_{p,s}``), i.e. each pair has the same weight.

A model appears in many pairs (as control, as treatment, or both), so the differences
are not independent. The standard error is therefore dyadic-robust: with
``e_p = d_p - beta`` and ``S_m = sum of e_p over the pairs containing model m``,

    meat = sum_m S_m^2 - sum_p e_p^2          (each pair has two models)
    Var(beta) = meat / P^2 * G / (G - 1)

where P is the number of pairs and G the number of distinct models. The 95% CI uses a
t distribution with G - 1 degrees of freedom. No multiple-testing correction, no
bootstrap, no classification: this is the minimal version.
"""

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy import stats


def pair_frame(df: pl.DataFrame, outcomes: list[str]) -> pl.DataFrame:
    """One row per (pair, dataset) from rows stacked as (control, treatment, ...).

    ``df`` is the long frame written by ``stat_analysis.py`` (``combined.parquet``) for
    one stat_case; each pair contributes a control row followed by its treatment row.
    Returns control outcomes under their own names, treatment outcomes as ``<o>__trt``,
    plus ``ctrl_model``, ``trt_model``, ``family``, ``dataset``, ``analysis_type``.
    """
    is_t = df['is_treatment'].to_numpy()
    if not ((is_t[0::2] == 0).all() and (is_t[1::2] == 1).all()):
        raise ValueError('rows are not ordered as (control, treatment) pairs')
    ctrl, trt = df[0::2], df[1::2]
    for col in ('dataset', 'analysis_type'):
        if (ctrl[col].to_numpy() != trt[col].to_numpy()).any():
            raise ValueError(f'control/treatment rows disagree on {col}')
    return ctrl.select(
        'analysis_type',
        'dataset',
        pl.col('model_name').alias('ctrl_model'),
        pl.col('arch_family').alias('family'),
        *outcomes,
    ).with_columns(
        trt['model_name'].alias('trt_model'),
        *[trt[o].alias(f'{o}__trt') for o in outcomes],
    )


def dyadic_mean(
    d: np.ndarray, ctrl: np.ndarray, trt: np.ndarray, level: float = 0.95
) -> dict:
    """Mean of the pair differences ``d`` with dyadic (model-union) standard error.

    ``ctrl`` and ``trt`` are the model ids of each pair. Returns beta, se, the
    confidence interval, the two-sided p-value (t with G - 1 df), the number of pairs
    and the number of models.
    """
    n = len(d)
    beta = float(d.mean())
    e = d - beta
    models, inv = np.unique(np.concatenate([ctrl, trt]), return_inverse=True)
    g = len(models)
    rows = np.r_[inv[:n], inv[n:]]
    cols = np.r_[np.arange(n), np.arange(n)]
    incidence = sp.csr_matrix((np.ones(2 * n), (rows, cols)), shape=(g, n))
    meat = float(((incidence @ e) ** 2).sum() - (e**2).sum())
    se = float(np.sqrt(max(meat, 0.0) * g / (g - 1))) / n
    half = float(stats.t.ppf(0.5 + level / 2, g - 1)) * se
    p = float(2 * stats.t.sf(abs(beta / se), g - 1)) if se > 0 else float('nan')
    return {
        'beta': beta,
        'se': se,
        'ci_lower': beta - half,
        'ci_upper': beta + half,
        'p_value': p,
        'n_pairs': n,
        'n_models': g,
    }


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (used by graph_signature_analysis.py)."""
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(pv)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out
