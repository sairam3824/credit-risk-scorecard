"""Population Stability Index (PSI) / Characteristic Stability.

PSI = Σ (A_i - E_i) * ln(A_i / E_i), with E the reference (training) distribution and A the
comparison distribution over bins fixed on the reference population.

Indicative screening guidelines (not regulatory thresholds):
  < 0.10 stable, 0.10–0.25 moderate shift, > 0.25 significant shift requiring investigation.

PSI measures a change in the *population* (inputs or scores). It does not measure
model performance: a population can shift while rank-ordering is preserved, and
performance can deteriorate without any visible shift (e.g. a change in the
relationship between characteristics and default). Performance deterioration can only
be confirmed with outcome (TARGET) data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

EPS = 1e-4


def psi_label(v: float) -> str:
    for upper, label in config.PSI_BANDS:
        if v < upper:
            return label
    return config.PSI_BANDS[-1][1]


def _psi_from_shares(e: np.ndarray, a: np.ndarray) -> float:
    e = np.clip(e, EPS, None)
    a = np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(expected, actual, n_bins: int = config.PSI_BINS,
                return_table: bool = False):
    """PSI for a continuous variable using quantile bins of the reference population.

    Missing values form an explicit extra bin.
    """
    e = pd.Series(np.asarray(expected, dtype="float64"))
    a = pd.Series(np.asarray(actual, dtype="float64"))
    edges = np.unique(np.nanquantile(e, np.linspace(0, 1, n_bins + 1)[1:-1]))

    def shares(s):
        idx = np.searchsorted(edges, s.to_numpy(), side="right")
        idx = np.where(s.isna().to_numpy(), len(edges) + 1, idx)
        return np.bincount(idx, minlength=len(edges) + 2) / len(s)

    es, as_ = shares(e), shares(a)
    keep = (es > 0) | (as_ > 0)
    val = _psi_from_shares(es[keep], as_[keep])
    if not return_table:
        return val
    labels = ([f"< {edges[0]:.4g}"] if len(edges) else []) + \
             [f"[{edges[i]:.4g}, {edges[i + 1]:.4g})" for i in range(len(edges) - 1)] + \
             ([f">= {edges[-1]:.4g}"] if len(edges) else ["all"]) + ["MISSING"]
    tbl = pd.DataFrame({"bin": labels, "expected_share": es, "actual_share": as_})[keep]
    e_c, a_c = np.clip(tbl["expected_share"], EPS, None), np.clip(tbl["actual_share"], EPS, None)
    tbl["psi_contrib"] = (a_c - e_c) * np.log(a_c / e_c)
    return val, tbl.reset_index(drop=True)


def psi_categorical(expected, actual) -> float:
    e = pd.Series(expected).astype("object").fillna("MISSING").astype(str)
    a = pd.Series(actual).astype("object").fillna("MISSING").astype(str)
    cats = sorted(set(e) | set(a))
    es = e.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    as_ = a.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi_from_shares(es, as_)


def psi_binned(expected_bins, actual_bins) -> float:
    """PSI on already-binned values (e.g. WoE bin ids of the scorecard)."""
    return psi_categorical(pd.Series(expected_bins).astype(str), pd.Series(actual_bins).astype(str))


def psi_report(ref: pd.DataFrame, comp: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """PSI of several variables between a reference and a comparison population."""
    rows = []
    for f in features:
        if f not in ref.columns or f not in comp.columns:
            continue
        if pd.api.types.is_numeric_dtype(ref[f]) and not pd.api.types.is_bool_dtype(ref[f]) \
                and ref[f].nunique() > 10:
            v = psi_numeric(ref[f], comp[f])
        else:
            v = psi_categorical(ref[f], comp[f])
        rows.append({"variable": f, "psi": v, "assessment": psi_label(v)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
