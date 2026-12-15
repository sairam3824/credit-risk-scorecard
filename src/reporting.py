"""Helpers to persist results and render Markdown reports from computed values only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

METRICS_PATH = config.MODELS_DIR / "metrics.json"


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    raise TypeError(type(o))


def load_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}


def save_metrics(update: dict) -> dict:
    m = load_metrics()
    m.update(update)
    METRICS_PATH.write_text(json.dumps(m, indent=2, default=_jsonable))
    return m


def md_table(df: pd.DataFrame, floatfmt: str = ".4f", index: bool = False, max_rows: int | None = None) -> str:
    d = df.copy()
    if max_rows is not None:
        d = d.head(max_rows)
    return d.to_markdown(index=index, floatfmt=floatfmt)


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    p = config.TABLES_DIR / f"{name}.csv"
    df.to_csv(p, index=index)
    return p


def write_report(name: str, text: str) -> Path:
    p = config.REPORTS_DIR / name
    p.write_text(text.strip() + "\n")
    return p


def fig_link(name: str, caption: str = "") -> str:
    return f"![{caption or name}](figures/{name}.png)"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"
