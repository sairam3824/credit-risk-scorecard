"""Credit approval cut-off strategy based on predicted PD.

Decision rule: approve an applicant if PD < cut-off (equivalently score > score cut-off).
No monetary data (interest income, LGD, recoveries, acquisition costs) are available, so
profitability is NOT estimated. Instead a transparent proxy is used:

    proxy_net_value = goods_approved - R * bads_approved

where R (BAD_TO_GOOD_COST_RATIOS) is an *assumed* ratio between the loss on one approved
bad applicant and the margin earned on one approved good applicant. Results are shown for
several R to make the sensitivity to that assumption explicit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def cutoff_metrics(y, pd_, cutoff: float) -> dict:
    y = np.asarray(y)
    p = np.asarray(pd_)
    approve = p < cutoff
    n, n_bad = len(y), int(y.sum())
    n_good = n - n_bad
    appr_bad = int((approve & (y == 1)).sum())
    appr_good = int((approve & (y == 0)).sum())
    rej_bad = n_bad - appr_bad
    rej_good = n_good - appr_good
    n_appr = int(approve.sum())
    return {
        "pd_cutoff": cutoff,
        "approval_rate": n_appr / n,
        "rejection_rate": 1 - n_appr / n,
        "approved_bad_rate": appr_bad / n_appr if n_appr else np.nan,
        "rejected_bad_rate": rej_bad / (n - n_appr) if n - n_appr else np.nan,
        "good_approval_rate": appr_good / n_good,      # share of goods accepted
        "bad_rejection_rate": rej_bad / n_bad,         # share of bads caught
        "false_approval_rate": appr_bad / n_bad,       # bads approved / all bads
        "false_rejection_rate": rej_good / n_good,     # goods rejected / all goods
        "approved_n": n_appr, "approved_good": appr_good, "approved_bad": appr_bad,
        "approved_per_10k": 10_000 * n_appr / n,
        "bads_per_10k_approved": 10_000 * appr_bad / n_appr if n_appr else np.nan,
    }


def threshold_table(y, pd_, cutoffs=None, cost_ratios=config.BAD_TO_GOOD_COST_RATIOS
                    ) -> pd.DataFrame:
    cutoffs = cutoffs if cutoffs is not None else [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09,
                                                   0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.50]
    rows = [cutoff_metrics(y, pd_, c) for c in cutoffs]
    df = pd.DataFrame(rows)
    for r in cost_ratios:
        df[f"proxy_value_R{r}_per_10k"] = (df["approved_good"] - r * df["approved_bad"]) * 10_000 / len(y)
    return df


def cutoff_for_approval_rate(pd_ref, approval_rate: float) -> float:
    """PD cut-off that approves the given share of the reference population."""
    return float(np.quantile(np.asarray(pd_ref), approval_rate))


def strategy_table(y, pd_, pd_reference=None,
                   targets: dict[str, float] = config.STRATEGY_APPROVAL_TARGETS) -> pd.DataFrame:
    """Conservative / Balanced / Growth strategies defined by target approval rates.

    Cut-offs are derived on ``pd_reference`` (training OOF PDs) and evaluated on (y, pd_).
    """
    ref = pd_ if pd_reference is None else pd_reference
    rows = []
    for name, rate in targets.items():
        c = cutoff_for_approval_rate(ref, rate)
        m = cutoff_metrics(y, pd_, c)
        m["strategy"] = name
        m["target_approval_rate"] = rate
        rows.append(m)
    df = pd.DataFrame(rows)
    for r in config.BAD_TO_GOOD_COST_RATIOS:
        df[f"proxy_value_R{r}_per_10k"] = (df["approved_good"] - r * df["approved_bad"]) * 10_000 / len(y)
    first = ["strategy", "target_approval_rate", "pd_cutoff"]
    return df[first + [c for c in df.columns if c not in first]]


def optimal_cutoff_proxy(y, pd_, cost_ratio: float, grid=None) -> float:
    """PD cut-off maximising goods_approved - R * bads_approved on the given data.

    Theory: approve while PD < 1 / (1 + R); the empirical optimum is reported to show
    the scorecard PDs are well calibrated if it lands near that value.
    """
    grid = grid if grid is not None else np.round(np.arange(0.01, 0.51, 0.005), 3)
    y = np.asarray(y)
    p = np.asarray(pd_)
    vals = [((p < c) & (y == 0)).sum() - cost_ratio * ((p < c) & (y == 1)).sum() for c in grid]
    return float(grid[int(np.argmax(vals))])


def decision_bands(pd_, approve_below: float, reject_above: float) -> np.ndarray:
    """LOW RISK -> APPROVE, MEDIUM -> MANUAL REVIEW, HIGH -> REJECT."""
    p = np.asarray(pd_)
    return np.where(p < approve_below, "APPROVE",
                    np.where(p >= reject_above, "REJECT", "MANUAL REVIEW"))


def decision_summary(y, pd_, approve_below: float, reject_above: float) -> pd.DataFrame:
    d = decision_bands(pd_, approve_below, reject_above)
    df = pd.DataFrame({"decision": d, "pd": np.asarray(pd_)})
    if y is not None:
        df["y"] = np.asarray(y)
    agg = {"n": ("pd", "size"), "pd_min": ("pd", "min"), "pd_max": ("pd", "max"),
           "mean_pd": ("pd", "mean")}
    if y is not None:
        agg["bads"] = ("y", "sum")
    g = df.groupby("decision").agg(**agg)
    g["share"] = g["n"] / g["n"].sum()
    if y is not None:
        g["observed_bad_rate"] = g["bads"] / g["n"]
        g["share_of_all_bads"] = g["bads"] / g["bads"].sum()
    order = ["APPROVE", "MANUAL REVIEW", "REJECT"]
    return g.reindex([o for o in order if o in g.index]).reset_index()
