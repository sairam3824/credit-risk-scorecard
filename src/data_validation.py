"""Data quality assessment: profiling, key integrity, relationships, outliers, leakage screening.

All functions return DataFrames/dicts so that results can be rendered in notebooks
and written to ``reports/data_quality_report.md``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

log = config.get_logger(__name__)

# Primary key(s) expected for each table
PRIMARY_KEYS = {
    "application_train": ["SK_ID_CURR"],
    "application_test": ["SK_ID_CURR"],
    "bureau": ["SK_ID_BUREAU"],
    "bureau_balance": ["SK_ID_BUREAU", "MONTHS_BALANCE"],
    "previous_application": ["SK_ID_PREV"],
    "pos_cash": ["SK_ID_PREV", "MONTHS_BALANCE"],
    "installments": None,  # no natural unique key (partial payments create several rows)
    "credit_card": ["SK_ID_PREV", "MONTHS_BALANCE"],
}

# Foreign-key relationships (child_table, child_key, parent_table, parent_key)
RELATIONSHIPS = [
    ("bureau", "SK_ID_CURR", "application", "SK_ID_CURR"),
    ("bureau_balance", "SK_ID_BUREAU", "bureau", "SK_ID_BUREAU"),
    ("previous_application", "SK_ID_CURR", "application", "SK_ID_CURR"),
    ("pos_cash", "SK_ID_PREV", "previous_application", "SK_ID_PREV"),
    ("installments", "SK_ID_PREV", "previous_application", "SK_ID_PREV"),
    ("credit_card", "SK_ID_PREV", "previous_application", "SK_ID_PREV"),
    ("pos_cash", "SK_ID_CURR", "application", "SK_ID_CURR"),
    ("installments", "SK_ID_CURR", "application", "SK_ID_CURR"),
    ("credit_card", "SK_ID_CURR", "application", "SK_ID_CURR"),
]


def table_overview(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows, columns, memory, dtype mix and overall missingness per table."""
    rows = []
    for name, df in tables.items():
        rows.append({
            "table": name,
            "rows": len(df),
            "columns": df.shape[1],
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 1),
            "numeric_cols": int(df.select_dtypes("number").shape[1]),
            "categorical_cols": int(df.select_dtypes(exclude="number").shape[1]),
            "cells_missing_pct": round(100 * df.isna().to_numpy().mean(), 2),
            "cols_with_missing": int(df.isna().any().sum()),
            "exact_duplicate_rows": int(df.duplicated().sum()),
        })
    return pd.DataFrame(rows)


def missing_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Missing-value count and percentage per column, sorted descending."""
    miss = df.isna().sum()
    out = pd.DataFrame({"missing": miss, "missing_pct": 100 * miss / len(df)})
    out["dtype"] = df.dtypes.astype(str)
    return out.sort_values("missing_pct", ascending=False)


def key_checks(name: str, df: pd.DataFrame) -> dict:
    """Check uniqueness of the primary key and count identifiers."""
    res = {"table": name}
    pk = PRIMARY_KEYS.get(name)
    if pk:
        res["primary_key"] = "+".join(pk)
        res["pk_duplicates"] = int(df.duplicated(subset=pk).sum())
    else:
        res["primary_key"] = "(none)"
        res["pk_duplicates"] = np.nan
    for k in ("SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU"):
        if k in df.columns:
            res[f"n_unique_{k}"] = int(df[k].nunique())
            res[f"null_{k}"] = int(df[k].isna().sum())
    return res


def relationship_checks(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Referential integrity: share of child keys found in the parent table.

    The parent 'application' is the union of train and test applicants.
    """
    app_ids = pd.Index(tables["application_train"]["SK_ID_CURR"]).union(
        tables["application_test"]["SK_ID_CURR"])
    train_ids = pd.Index(tables["application_train"]["SK_ID_CURR"])
    rows = []
    for child, ck, parent, pk in RELATIONSHIPS:
        if child not in tables:
            continue
        child_keys = pd.Index(tables[child][ck].dropna().unique())
        parent_keys = app_ids if parent == "application" else pd.Index(tables[parent][pk].unique())
        matched = child_keys.isin(parent_keys).mean()
        row = {"child": child, "child_key": ck, "parent": parent,
               "distinct_child_keys": len(child_keys),
               "pct_child_keys_in_parent": round(100 * matched, 2),
               "rows_per_key_mean": round(len(tables[child]) / max(len(child_keys), 1), 2)}
        if parent == "application":
            row["pct_train_applicants_covered"] = round(100 * train_ids.isin(child_keys).mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def target_distribution(app_train: pd.DataFrame) -> pd.DataFrame:
    vc = app_train[config.TARGET].value_counts().sort_index()
    out = pd.DataFrame({"count": vc, "share_pct": 100 * vc / vc.sum()})
    out.index = out.index.map({0: "0 - repaid (good)", 1: "1 - payment difficulties (bad)"})
    return out


def imbalance_summary(app_train: pd.DataFrame) -> dict:
    y = app_train[config.TARGET]
    bad = int(y.sum())
    good = int(len(y) - bad)
    return {"n": len(y), "bad": bad, "good": good, "bad_rate": bad / len(y),
            "good_bad_ratio": good / bad}


def outlier_profile(df: pd.DataFrame, cols: list[str] | None = None, k: float = 3.0) -> pd.DataFrame:
    """Robust outlier screen: share of values outside [Q1 - k*IQR, Q3 + k*IQR] plus sentinels.

    k = 3 ("extreme" outliers) is used because financial amounts are legitimately skewed.
    """
    cols = cols or [c for c in df.select_dtypes("number").columns
                    if not c.startswith("SK_ID") and c != config.TARGET]
    rows = []
    for c in cols:
        s = df[c].dropna().astype("float64")
        if s.nunique() <= 2 or s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        rows.append({
            "column": c, "min": s.min(), "p01": s.quantile(0.01), "median": s.median(),
            "p99": s.quantile(0.99), "max": s.max(),
            "extreme_outlier_pct": round(100 * ((s < lo) | (s > hi)).mean(), 3) if iqr > 0 else 0.0,
            "sentinel_365243_count": int((s == config.DAYS_ANOMALY).sum()),
        })
    return pd.DataFrame(rows).sort_values("extreme_outlier_pct", ascending=False)


def near_constant_columns(df: pd.DataFrame, threshold: float = 0.995) -> pd.DataFrame:
    """Columns where the most frequent value covers >= threshold of non-missing rows."""
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        if s.empty:
            continue
        top = s.value_counts(normalize=True).iloc[0]
        if top >= threshold:
            rows.append({"column": c, "top_value_share": round(top, 5)})
    return pd.DataFrame(rows)


def temporal_leakage_screen(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Check that relative-time variables in historical tables refer to the past.

    Every DAYS_*/MONTHS_* column is measured relative to the *current* application
    date, so values > 0 would indicate information from after the application. Some
    columns legitimately contain planned future dates (e.g. scheduled end dates), which
    are known at application time; they are flagged for interpretation, not removed.
    """
    rows = []
    for name, df in tables.items():
        if name.startswith("application"):
            continue
        for c in df.columns:
            if c.startswith(("DAYS_", "MONTHS_")):
                s = df[c].dropna()
                s = s[s != config.DAYS_ANOMALY]
                pos = int((s > 0).sum())
                rows.append({"table": name, "column": c, "min": float(s.min()),
                             "max": float(s.max()), "rows_positive": pos,
                             "pct_positive": round(100 * pos / max(len(s), 1), 3)})
    return pd.DataFrame(rows)


def application_exclusion_list(app: pd.DataFrame) -> pd.DataFrame:
    """Variables excluded from modelling and why."""
    rows = [{"variable": "SK_ID_CURR", "reason": "Identifier – no predictive meaning"},
            {"variable": "TARGET", "reason": "Target variable"},
            {"variable": "CODE_GENDER", "reason": "Protected characteristic – fair-lending exclusion"},
            {"variable": "NAME_FAMILY_STATUS", "reason": "Marital status – fair-lending exclusion (e.g. ECOA)"},
            {"variable": "WEEKDAY_APPR_PROCESS_START", "reason": "Process artefact – no causal credit meaning"},
            {"variable": "HOUR_APPR_PROCESS_START", "reason": "Process artefact – no causal credit meaning"}]
    nc = near_constant_columns(app.drop(columns=[config.TARGET], errors="ignore"))
    for _, r in nc.iterrows():
        rows.append({"variable": r["column"],
                     "reason": f"Near-constant ({100 * r['top_value_share']:.2f}% single value)"})
    return pd.DataFrame(rows).drop_duplicates("variable")
