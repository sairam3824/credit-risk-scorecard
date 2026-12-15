"""Cleaning rules for the application table and the train / validation split.

The same ``clean_application`` function is applied to Kaggle train and test so that
training and inference preprocessing are identical.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

log = config.get_logger(__name__)


def clean_application(df: pd.DataFrame) -> pd.DataFrame:
    """Apply documented, deterministic cleaning rules to application_{train|test}.

    Rules
    -----
    * DAYS_EMPLOYED == 365243 is a sentinel (≈ pensioners / unemployed). It is replaced by
      NaN and an explicit flag DAYS_EMPLOYED_ANOM is kept, so the information is not lost.
    * 'XNA' (not available) in CODE_GENDER / ORGANIZATION_TYPE is set to missing.
    * DAYS_LAST_PHONE_CHANGE == 0 is kept (genuine same-day change), no imputation.
    * No target-based imputation is performed here; missing values are handled
      explicitly by the WoE binning (own bin) and natively by XGBoost.
    """
    df = df.copy()
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == config.DAYS_ANOMALY).astype(np.int8)
    df.loc[df["DAYS_EMPLOYED"] == config.DAYS_ANOMALY, "DAYS_EMPLOYED"] = np.nan
    for col in ("CODE_GENDER", "ORGANIZATION_TYPE"):
        if col in df.columns:
            s = df[col].astype("object")
            df[col] = s.where(s != "XNA", np.nan).astype("category")
    return df


def split_train_valid(df: pd.DataFrame, valid_size: float = config.VALID_SIZE,
                      seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified random train / validation split of the labelled data.

    Note: the Home Credit data contain no application date, so a genuine
    out-of-time split is impossible; this is an out-of-sample (not out-of-time) split.
    """
    if config.TARGET not in df.columns:
        raise ValueError("split_train_valid requires a labelled frame with TARGET")
    tr, va = train_test_split(df, test_size=valid_size, stratify=df[config.TARGET],
                              random_state=seed)
    log.info("Split: train %s (bad rate %.4f) | valid %s (bad rate %.4f)",
             f"{len(tr):,}", tr[config.TARGET].mean(), f"{len(va):,}", va[config.TARGET].mean())
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def model_feature_columns(df: pd.DataFrame, extra_exclude: list[str] | None = None) -> list[str]:
    """All candidate feature columns (excludes ids, target and policy exclusions)."""
    excl = set(config.EXCLUDE_FROM_MODEL) | {config.TARGET, config.ID_COL} | set(extra_exclude or [])
    return [c for c in df.columns if c not in excl]
