"""Discrimination, calibration and classification metrics for PD models.

Business reading of the main metrics
* ROC-AUC  – probability that a randomly chosen bad applicant receives a higher PD than a
             randomly chosen good one (rank-ordering power).
* Gini     – 2*AUC - 1, the industry-standard rank-ordering metric for scorecards.
* KS       – maximum separation between the cumulative good and bad distributions; the
             score at which the model best separates goods from bads.
* Brier / log loss – accuracy of the PD *levels* (relevant for pricing, provisioning, IFRS 9).
* Precision / recall / F1 – depend on a chosen threshold; they describe decisions, not
             the model itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)


def gini(y, p) -> float:
    return 2 * roc_auc_score(y, p) - 1


def ks_statistic(y, p) -> tuple[float, float]:
    """KS = max |CDF_bad(t) - CDF_good(t)| over thresholds t; returns (ks, threshold)."""
    y = np.asarray(y)
    p = np.asarray(p, dtype="float64")
    order = np.argsort(p)
    p_sorted, y_sorted = p[order], y[order]
    n_bad, n_good = y.sum(), len(y) - y.sum()
    cum_bad = np.cumsum(y_sorted) / n_bad
    cum_good = np.cumsum(1 - y_sorted) / n_good
    # evaluate only at the last occurrence of each distinct score (ties)
    last = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    diff = np.abs(cum_good - cum_bad)[last]
    i = int(np.argmax(diff))
    return float(diff[i]), float(p_sorted[last][i])


def ks_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Decile table ordered from riskiest to safest: counts, bad rate, cumulative distributions, KS."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, dtype="float64")})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), n_bins,
                           labels=range(1, n_bins + 1))
    g = df.groupby("decile", observed=True).agg(n=("y", "size"), bad=("y", "sum"),
                                                 p_min=("p", "min"), p_max=("p", "max"),
                                                 p_mean=("p", "mean"))
    g["good"] = g["n"] - g["bad"]
    g["bad_rate"] = g["bad"] / g["n"]
    g["cum_bad_pct"] = g["bad"].cumsum() / g["bad"].sum()
    g["cum_good_pct"] = g["good"].cumsum() / g["good"].sum()
    g["ks"] = (g["cum_bad_pct"] - g["cum_good_pct"]).abs()
    g["lift"] = g["bad_rate"] / df["y"].mean()
    g["cum_lift"] = (g["bad"].cumsum() / g["n"].cumsum()) / df["y"].mean()
    return g.reset_index()


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted PD vs observed default rate by predicted-PD decile."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p, dtype="float64")})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    g = df.groupby("bin", observed=True).agg(n=("y", "size"), predicted_pd=("p", "mean"),
                                             observed_dr=("y", "mean"))
    g["abs_diff"] = (g["predicted_pd"] - g["observed_dr"]).abs()
    return g.reset_index()


def hosmer_lemeshow(y, p, n_bins: int = 10) -> tuple[float, float]:
    """Hosmer–Lemeshow goodness-of-fit statistic and p-value (df = n_bins - 2).

    With hundreds of thousands of observations the test is extremely powerful and
    flags even tiny miscalibration, so it is reported together with the calibration table.
    """
    from scipy.stats import chi2
    t = calibration_table(y, p, n_bins)
    exp_bad = t["predicted_pd"] * t["n"]
    obs_bad = t["observed_dr"] * t["n"]
    exp_good = t["n"] - exp_bad
    obs_good = t["n"] - obs_bad
    stat = float((((obs_bad - exp_bad) ** 2) / exp_bad + ((obs_good - exp_good) ** 2) / exp_good).sum())
    return stat, float(chi2.sf(stat, n_bins - 2))


def threshold_metrics(y, p, threshold: float) -> dict:
    """Classification metrics treating PD >= threshold as predicted bad (reject)."""
    y = np.asarray(y)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold,
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "predicted_bad_rate": float(pred.mean())}


def best_f1_threshold(y, p) -> float:
    """Threshold maximising F1 – should be learned on training/OOF data only."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0)[:-1]
    return float(thr[int(np.argmax(f1))])


def evaluate(y, p, threshold: float | None = None, name: str = "") -> dict:
    """Full metric set for one model on one dataset."""
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype="float64"), 1e-7, 1 - 1e-7)
    auc = roc_auc_score(y, p)
    ks, ks_thr = ks_statistic(y, p)
    out = {"model": name, "n": len(y), "bad_rate": float(y.mean()), "roc_auc": auc,
           "gini": 2 * auc - 1, "ks": ks, "ks_threshold": ks_thr,
           "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p),
           "mean_pd": float(p.mean())}
    if threshold is not None:
        out.update(threshold_metrics(y, p, threshold))
    return out


def curves(y, p) -> dict:
    """ROC and PR curve coordinates (for plotting)."""
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    return {"fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec}
