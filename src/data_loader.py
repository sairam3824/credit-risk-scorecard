"""Memory-efficient loading of the Home Credit raw tables with Parquet caching.

Raw CSVs in ``data/raw`` are read once, numerical columns are down-cast
(float64 -> float32, int64 -> smallest int), low-cardinality strings become
``category`` and the result is cached as Parquet in ``data/processed``.
Raw files are never modified.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

log = config.get_logger(__name__)

# Identifier columns must stay int64 – they are join keys.
_ID_COLS = {"SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU"}


def reduce_memory(df: pd.DataFrame, cat_max_unique_share: float = 0.5) -> pd.DataFrame:
    """Down-cast numeric columns and convert object columns to category.

    Float columns become float32 (sufficient precision for amounts/ratios used here).
    Integer columns are down-cast to the smallest signed type that holds their range.
    """
    for col in df.columns:
        if col in _ID_COLS:
            continue
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            df[col] = s.astype(np.float32)
        elif pd.api.types.is_integer_dtype(s):
            df[col] = pd.to_numeric(s, downcast="integer")
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            if s.nunique(dropna=True) <= max(50, cat_max_unique_share * len(s)):
                df[col] = s.astype("category")
    return df


def _raw_path(name: str) -> Path:
    if name not in config.RAW_FILES:
        raise KeyError(f"Unknown table '{name}'. Valid: {sorted(config.RAW_FILES)}")
    path = config.RAW_DIR / config.RAW_FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"Required raw file not found: {path}\n"
            "Download the Kaggle 'Home Credit Default Risk' data "
            "(https://www.kaggle.com/competitions/home-credit-default-risk/data), e.g.\n"
            "  kaggle competitions download -c home-credit-default-risk\n"
            "and unzip all CSVs into data/raw/ (or the Dataset/ folder it links to)."
        )
    return path


def load_table(name: str, use_cache: bool = True) -> pd.DataFrame:
    """Load one raw table, using the Parquet cache when available."""
    cache = config.PROCESSED_DIR / f"raw_{name}.parquet"
    if use_cache and cache.exists():
        df = pd.read_parquet(cache)
        log.info("Loaded %s from cache: %s rows x %s cols", name, f"{len(df):,}", df.shape[1])
        return df

    path = _raw_path(name)
    encoding = "latin-1" if name == "columns_description" else None
    log.info("Reading %s ...", path.name)
    df = pd.read_csv(path, encoding=encoding)
    if name == "columns_description":
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        # The dictionary names the bureau id 'SK_BUREAU_ID'; the table uses 'SK_ID_BUREAU'.
        df["Row"] = df["Row"].str.strip().replace({"SK_BUREAU_ID": "SK_ID_BUREAU"})
        return df
    mem_before = df.memory_usage(deep=True).sum() / 1e6
    df = reduce_memory(df)
    mem_after = df.memory_usage(deep=True).sum() / 1e6
    log.info("%s: %s rows, memory %.0f MB -> %.0f MB", name, f"{len(df):,}", mem_before, mem_after)
    df.to_parquet(cache, index=False)
    gc.collect()
    return df


def load_all(names: list[str] | None = None, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """Load several tables into a dict (beware memory when loading everything)."""
    names = names or [n for n in config.RAW_FILES if n != "columns_description"]
    return {n: load_table(n, use_cache) for n in names}


def load_data_dictionary() -> pd.DataFrame:
    return load_table("columns_description", use_cache=False)


def check_raw_files() -> pd.DataFrame:
    """Return a table of the expected raw files, whether they exist and their size."""
    rows = []
    for name, fname in config.RAW_FILES.items():
        p = config.RAW_DIR / fname
        rows.append({"table": name, "file": fname, "exists": p.exists(),
                     "size_mb": round(p.stat().st_size / 1e6, 1) if p.exists() else None})
    return pd.DataFrame(rows)
