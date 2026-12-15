"""Weight of Evidence (WoE) binning and Information Value (IV).

Conventions (used consistently across the project)
--------------------------------------------------
* Good = TARGET 0, Bad = TARGET 1.
* WoE_i = ln( %Good_i / %Bad_i ), computed with additive smoothing:
      %Good_i = (good_i + s) / (G + s*k),   %Bad_i = (bad_i + s) / (B + s*k)
  where k is the number of bins and s = config.WOE_SMOOTHING. Positive WoE => lower risk.
* IV = Σ (%Good_i - %Bad_i) * WoE_i.

Numerical binning (``method="monotonic"``, the scorecard default)
1. Missing values get their own bin (merged into the closest-risk bin if tiny).
2. Fine classing: up to ``FINE_BINS`` quantile bins on non-missing values.
3. The risk trend direction is estimated from the fine bins (weighted correlation
   between bin order and bad rate).
4. Adjacent bins violating that monotonic direction are merged (pool-adjacent-violators).
5. Bins below ``MIN_BIN_SHARE`` of the population are merged with the adjacent bin of
   most similar bad rate; then the closest adjacent pairs are merged until ≤ ``MAX_BINS``.

Categorical binning: rare categories (< ``RARE_CATEGORY_SHARE``) are pooled into
"OTHER", missing becomes the category "MISSING"; categories are ordered by bad rate and
adjacent groups are merged to respect the minimum population and maximum bin count.
Unseen categories at transform time map to the "OTHER" group if it exists, otherwise
to a neutral WoE of 0.

Only training data (X, y) are used in ``fit``; ``transform`` never sees a target.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from . import config

log = config.get_logger(__name__)
MISSING = "MISSING"
OTHER = "OTHER"


# --------------------------------------------------------------------------------------
# core statistics
# --------------------------------------------------------------------------------------
def woe_iv_from_counts(good: np.ndarray, bad: np.ndarray,
                       smoothing: float = config.WOE_SMOOTHING) -> tuple[np.ndarray, np.ndarray]:
    """Return (woe per bin, iv contribution per bin) from good/bad counts."""
    good = np.asarray(good, dtype="float64")
    bad = np.asarray(bad, dtype="float64")
    k = len(good)
    dist_good = (good + smoothing) / (good.sum() + smoothing * k)
    dist_bad = (bad + smoothing) / (bad.sum() + smoothing * k)
    woe = np.log(dist_good / dist_bad)
    iv = (dist_good - dist_bad) * woe
    return woe, iv


def iv_strength(iv: float) -> str:
    for upper, label in config.IV_BANDS:
        if iv < upper:
            return label
    return config.IV_BANDS[-1][1]


def _weighted_trend(bad_rate: np.ndarray, n: np.ndarray) -> int:
    """+1 if bad rate increases with bin order, -1 otherwise (weighted Pearson)."""
    idx = np.arange(len(bad_rate), dtype="float64")
    w = n / n.sum()
    mi, mb = (w * idx).sum(), (w * bad_rate).sum()
    cov = (w * (idx - mi) * (bad_rate - mb)).sum()
    return 1 if cov >= 0 else -1


def is_monotonic(values: np.ndarray, tol: float = 1e-12) -> bool:
    d = np.diff(np.asarray(values, dtype="float64"))
    return bool(np.all(d >= -tol) or np.all(d <= tol))


# --------------------------------------------------------------------------------------
# merging helpers operating on bin-level stats (lists of [n, bad] per contiguous bin)
# --------------------------------------------------------------------------------------
def _merge(stats: list[list[float]], edges: list[float], i: int) -> None:
    """Merge bin i with bin i+1 in place (edges holds interior cut points)."""
    stats[i] = [stats[i][0] + stats[i + 1][0], stats[i][1] + stats[i + 1][1]]
    del stats[i + 1]
    del edges[i]


def _rate(s):
    return s[1] / s[0] if s[0] > 0 else 0.0


def merge_monotonic(stats, edges, direction):
    """Pool adjacent violators until bad rates follow ``direction`` (+1 increasing)."""
    changed = True
    while changed and len(stats) > 1:
        changed = False
        for i in range(len(stats) - 1):
            r0, r1 = _rate(stats[i]), _rate(stats[i + 1])
            if (direction > 0 and r1 < r0) or (direction < 0 and r1 > r0):
                _merge(stats, edges, i)
                changed = True
                break


def merge_small(stats, edges, min_count):
    """Merge bins smaller than min_count with the neighbour of most similar bad rate."""
    while len(stats) > 1:
        sizes = [s[0] for s in stats]
        i = int(np.argmin(sizes))
        if sizes[i] >= min_count:
            break
        if i == 0:
            j = 0
        elif i == len(stats) - 1:
            j = i - 1
        else:
            left = abs(_rate(stats[i]) - _rate(stats[i - 1]))
            right = abs(_rate(stats[i]) - _rate(stats[i + 1]))
            j = i - 1 if left <= right else i
        _merge(stats, edges, j)


def merge_to_max_bins(stats, edges, max_bins):
    """Merge the adjacent pair with the closest bad rate until len(stats) <= max_bins."""
    while len(stats) > max_bins:
        diffs = [abs(_rate(stats[i]) - _rate(stats[i + 1])) for i in range(len(stats) - 1)]
        _merge(stats, edges, int(np.argmin(diffs)))


# --------------------------------------------------------------------------------------
# single-feature binner
# --------------------------------------------------------------------------------------
@dataclass
class FeatureBinning:
    """Fitted binning for one feature."""
    name: str
    kind: str                                  # "numeric" | "categorical"
    method: str = "monotonic"
    edges: list[float] = field(default_factory=list)            # numeric interior cut points
    cat_groups: dict[str, int] = field(default_factory=dict)    # category -> bin id
    missing_bin: int | None = None             # bin id receiving missing values
    missing_own_bin: bool = False
    woe: np.ndarray | None = None
    iv_bins: np.ndarray | None = None
    table: pd.DataFrame | None = None
    iv: float = 0.0
    direction: int = 0                         # numeric risk trend (+1 bad rate increases)
    n_bins: int = 0

    # ---------------- bin assignment ----------------
    def bin_index(self, x: pd.Series) -> np.ndarray:
        """Map raw values to bin ids (int array)."""
        if self.kind == "numeric":
            v = pd.to_numeric(x, errors="coerce").to_numpy(dtype="float64")
            idx = np.searchsorted(np.asarray(self.edges, dtype="float64"), v, side="right")
            miss = np.isnan(v)
            n_num = len(self.edges) + 1
            idx = idx.astype("int64")
            if self.missing_bin is not None:
                idx[miss] = self.missing_bin
            else:  # no missing in training: assign to the neutral "-1" bin
                idx[miss] = -1
            idx[(~miss) & (idx >= n_num)] = n_num - 1
            return idx
        s = x.astype("object").where(x.notna(), MISSING).astype(str)
        default = self.cat_groups.get(OTHER, -1)
        return s.map(self.cat_groups).fillna(default).astype("int64").to_numpy()

    def transform(self, x: pd.Series) -> np.ndarray:
        idx = self.bin_index(x)
        woe = np.append(self.woe, 0.0)       # index -1 -> neutral WoE 0
        return woe[idx].astype("float64")


class WoEBinner:
    """Fit/transform WoE binning for many features."""

    def __init__(self, method: str = "monotonic", fine_bins: int = config.FINE_BINS,
                 max_bins: int = config.MAX_BINS, min_bin_share: float = config.MIN_BIN_SHARE,
                 min_missing_share: float = config.MIN_MISSING_SHARE,
                 rare_share: float = config.RARE_CATEGORY_SHARE,
                 smoothing: float = config.WOE_SMOOTHING):
        if method not in {"monotonic", "quantile", "equal_width", "tree"}:
            raise ValueError(f"Unknown binning method {method}")
        self.method = method
        self.fine_bins = fine_bins
        self.max_bins = max_bins
        self.min_bin_share = min_bin_share
        self.min_missing_share = min_missing_share
        self.rare_share = rare_share
        self.smoothing = smoothing
        self.bins_: dict[str, FeatureBinning] = {}

    # ---------------------------------------------------------------- numeric
    def _numeric_cuts(self, v: np.ndarray, yv: np.ndarray) -> tuple[list[float], int]:
        """Return interior cut points for non-missing values according to self.method."""
        n = len(v)
        uniq = np.unique(v)
        if len(uniq) <= 1:
            return [], 0
        if self.method == "equal_width":
            lo, hi = np.quantile(v, [0.01, 0.99])
            if hi <= lo:
                lo, hi = uniq[0], uniq[-1]
            cuts = list(np.linspace(lo, hi, self.max_bins + 1)[1:-1])
            cuts = sorted(set(c for c in cuts if uniq[0] < c <= uniq[-1]))
            return cuts, 0
        if self.method == "tree":
            tree = DecisionTreeClassifier(max_leaf_nodes=self.max_bins,
                                          min_samples_leaf=max(int(self.min_bin_share * n), 1),
                                          random_state=config.RANDOM_SEED)
            tree.fit(v.reshape(-1, 1), yv)
            thr = tree.tree_.threshold[tree.tree_.feature >= 0]
            # tree splits are "<= t"; our bins are [a, b) so shift to next representable value
            return sorted(np.nextafter(thr, np.inf).tolist()), 0

        # fine classing (quantile or monotonic)
        n_fine = self.fine_bins if self.method == "monotonic" else self.max_bins
        if len(uniq) <= n_fine:
            cuts = list(uniq[1:])          # each distinct value its own bin: [u_i, u_{i+1})
        else:
            q = np.quantile(v, np.linspace(0, 1, n_fine + 1)[1:-1])
            cuts = sorted(set(q.tolist()) - {uniq[0]})
            cuts = [c for c in cuts if c > uniq[0]]
        if self.method == "quantile":
            return cuts, 0

        # coarse classing: monotonic merging on bin-level stats
        idx = np.searchsorted(np.asarray(cuts), v, side="right")
        k = len(cuts) + 1
        cnt = np.bincount(idx, minlength=k).astype(float)
        bad = np.bincount(idx, weights=yv, minlength=k).astype(float)
        stats = [[cnt[i], bad[i]] for i in range(k) if cnt[i] > 0]
        cuts = [cuts[i - 1] for i in range(1, k) if cnt[i] > 0]   # drop empty bins (bin 0 holds the minimum)
        direction = _weighted_trend(np.array([_rate(s) for s in stats]),
                                    np.array([s[0] for s in stats]))
        merge_monotonic(stats, cuts, direction)
        merge_small(stats, cuts, self.min_bin_share * self._n_total)
        merge_to_max_bins(stats, cuts, self.max_bins)
        return cuts, direction

    def _fit_numeric(self, name: str, x: pd.Series, y: np.ndarray) -> FeatureBinning:
        v = pd.to_numeric(x, errors="coerce").to_numpy(dtype="float64")
        miss = np.isnan(v)
        fb = FeatureBinning(name=name, kind="numeric", method=self.method)
        cuts, direction = self._numeric_cuts(v[~miss], y[~miss]) if (~miss).any() else ([], 0)
        fb.edges, fb.direction = [float(c) for c in cuts], direction
        n_num = len(fb.edges) + 1
        if miss.any():
            if miss.mean() >= self.min_missing_share:
                fb.missing_bin, fb.missing_own_bin = n_num, True
            else:  # tiny missing group: merge into the bin with the closest bad rate
                idx = np.searchsorted(np.asarray(fb.edges), v[~miss], side="right")
                rates = np.array([y[~miss][idx == i].mean() if (idx == i).any() else np.inf
                                  for i in range(n_num)])
                fb.missing_bin = int(np.argmin(np.abs(rates - y[miss].mean())))
        return fb

    # ---------------------------------------------------------------- categorical
    def _fit_categorical(self, name: str, x: pd.Series, y: np.ndarray) -> FeatureBinning:
        s = x.astype("object").where(x.notna(), MISSING).astype(str)
        share = s.value_counts(normalize=True)
        rare = set(share[share < self.rare_share].index)
        s2 = s.where(~s.isin(rare), OTHER)
        g = pd.DataFrame({"c": s2.to_numpy(), "y": y}).groupby("c")["y"].agg(["size", "sum"])
        g["rate"] = g["sum"] / g["size"]
        g = g.sort_values("rate")
        cats = [[c] for c in g.index]
        stats = [[float(r["size"]), float(r["sum"])] for _, r in g.iterrows()]
        edges = _CatEdges(cats, list(range(len(stats) - 1)))  # merge helpers need an edge list
        merge_small(stats, edges, self.min_bin_share * self._n_total)
        merge_to_max_bins(stats, edges, self.max_bins)
        groups = {}
        for b, members in enumerate(cats):
            for c in members:
                groups[c] = b
        for c in rare:
            groups[c] = groups[OTHER] if OTHER in groups else groups.get(c, 0)
        fb = FeatureBinning(name=name, kind="categorical", method="category_grouping",
                            cat_groups=groups)
        return fb

    # ---------------------------------------------------------------- table
    def _finalise(self, fb: FeatureBinning, x: pd.Series, y: np.ndarray) -> FeatureBinning:
        idx = fb.bin_index(x)
        if fb.kind == "numeric":
            k = len(fb.edges) + 1 + (1 if fb.missing_own_bin else 0)
        else:
            k = max(fb.cat_groups.values()) + 1
        cnt = np.bincount(idx, minlength=k).astype(float)
        bad = np.bincount(idx, weights=y, minlength=k).astype(float)
        good = cnt - bad
        woe, ivb = woe_iv_from_counts(good, bad, self.smoothing)
        fb.woe, fb.iv_bins, fb.iv, fb.n_bins = woe, ivb, float(ivb.sum()), k
        labels = self._labels(fb, k)
        tbl = pd.DataFrame({
            "feature": fb.name, "bin": np.arange(k), "label": labels, "count": cnt.astype(int),
            "share": cnt / cnt.sum(), "good": good.astype(int), "bad": bad.astype(int),
            "bad_rate": np.divide(bad, cnt, out=np.zeros_like(bad), where=cnt > 0),
            "dist_good": (good + self.smoothing) / (good.sum() + self.smoothing * k),
            "dist_bad": (bad + self.smoothing) / (bad.sum() + self.smoothing * k),
            "woe": woe, "iv_contrib": ivb})
        fb.table = tbl
        return fb

    @staticmethod
    def _labels(fb: FeatureBinning, k: int) -> list[str]:
        if fb.kind == "numeric":
            e = [-np.inf] + fb.edges + [np.inf]
            labs = [f"[{_fmt(e[i])}, {_fmt(e[i + 1])})" for i in range(len(e) - 1)]
            if fb.missing_own_bin:
                labs.append(MISSING)
            elif fb.missing_bin is not None:
                labs[fb.missing_bin] += " + MISSING"
            return labs
        inv: dict[int, list[str]] = {}
        for c, b in fb.cat_groups.items():
            inv.setdefault(b, []).append(c)
        return [", ".join(sorted(inv.get(b, []))) for b in range(k)]

    # ---------------------------------------------------------------- public API
    def fit(self, X: pd.DataFrame, y: pd.Series, features: list[str] | None = None) -> "WoEBinner":
        features = features or list(X.columns)
        yv = np.asarray(y, dtype="float64")
        if set(np.unique(yv)) - {0.0, 1.0}:
            raise ValueError("y must be binary 0/1")
        self._n_total = len(yv)
        for f in features:
            x = X[f]
            try:
                if is_categorical_like(x):
                    fb = self._fit_categorical(f, x, yv)
                else:
                    fb = self._fit_numeric(f, x, yv)
                self.bins_[f] = self._finalise(fb, x, yv)
            except Exception as exc:  # keep going; a single bad feature must not stop the run
                log.warning("Binning failed for %s: %s", f, exc)
        log.info("WoE binning (%s) fitted for %d features", self.method, len(self.bins_))
        return self

    def transform(self, X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        features = features or list(self.bins_)
        missing = [f for f in features if f not in self.bins_]
        if missing:
            raise KeyError(f"Features not fitted: {missing[:5]}")
        return pd.DataFrame({f"{f}_WOE": self.bins_[f].transform(X[f]) for f in features},
                            index=X.index)

    def iv_table(self) -> pd.DataFrame:
        rows = []
        for f, fb in self.bins_.items():
            t = fb.table
            non_missing = t[t["label"] != MISSING] if fb.kind == "numeric" else t
            rows.append({"feature": f, "type": fb.kind, "iv": fb.iv, "strength": iv_strength(fb.iv),
                         "n_bins": fb.n_bins,
                         "monotonic_woe": is_monotonic(non_missing["woe"].to_numpy())
                         if fb.kind == "numeric" else np.nan,
                         "trend": {1: "bad rate ↑ with value", -1: "bad rate ↓ with value",
                                   0: ""}.get(fb.direction, ""),
                         "missing_own_bin": fb.missing_own_bin})
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def binning_table(self, features: list[str] | None = None) -> pd.DataFrame:
        features = features or list(self.bins_)
        return pd.concat([self.bins_[f].table for f in features], ignore_index=True)

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "WoEBinner":
        with open(path, "rb") as fh:
            return pickle.load(fh)


class _CatEdges(list):
    """Adapter so the numeric merge helpers also merge category member lists."""

    def __init__(self, cats: list[list[str]], edges: list[int]):
        super().__init__(edges)
        self.cats = cats

    def __delitem__(self, i):
        self.cats[i] = self.cats[i] + self.cats[i + 1]
        del self.cats[i + 1]
        super().__delitem__(i)


def is_categorical_like(x: pd.Series) -> bool:
    """True for category / string / object / bool columns (pandas 2 and 3 string dtypes)."""
    return (not pd.api.types.is_numeric_dtype(x)) or pd.api.types.is_bool_dtype(x)


def _fmt(v: float) -> str:
    if np.isinf(v):
        return "-inf" if v < 0 else "inf"
    av = abs(v)
    if av >= 1000:
        return f"{v:,.0f}"
    if av >= 10:
        return f"{v:.1f}"
    return f"{v:.4g}"


# --------------------------------------------------------------------------------------
# method comparison
# --------------------------------------------------------------------------------------
def iv_on_data(fb: FeatureBinning, x: pd.Series, y: np.ndarray,
               smoothing: float = config.WOE_SMOOTHING) -> tuple[float, bool]:
    """IV of a fitted binning re-computed on other data (e.g. validation) + WoE monotonicity."""
    idx = fb.bin_index(x)
    k = fb.n_bins
    idx = np.where(idx < 0, k, idx)
    cnt = np.bincount(idx, minlength=k + 1)[:k].astype(float)
    bad = np.bincount(idx, weights=y, minlength=k + 1)[:k].astype(float)
    woe, ivb = woe_iv_from_counts(cnt - bad, bad, smoothing)
    if fb.kind == "numeric":
        n_num = len(fb.edges) + 1
        mono = is_monotonic(woe[:n_num])
    else:
        mono = np.nan
    return float(ivb.sum()), mono


def compare_binning_methods(X_tr: pd.DataFrame, y_tr: pd.Series, X_va: pd.DataFrame,
                            y_va: pd.Series, features: list[str]) -> pd.DataFrame:
    """Compare equal-width, quantile, decision-tree and monotonic binning.

    Bins are fitted on training data only; the validation IV and validation WoE
    monotonicity show how well each scheme generalises.
    """
    rows = []
    yv = np.asarray(y_va, dtype="float64")
    for method in ("equal_width", "quantile", "tree", "monotonic"):
        b = WoEBinner(method=method).fit(X_tr, y_tr, features)
        for f in features:
            if f not in b.bins_:
                continue
            fb = b.bins_[f]
            iv_va, mono_va = iv_on_data(fb, X_va[f], yv)
            t = fb.table
            nm = t[t["label"] != MISSING]
            rows.append({"feature": f, "method": method, "n_bins": fb.n_bins, "iv_train": fb.iv,
                         "iv_valid": iv_va, "monotonic_train": is_monotonic(nm["woe"].to_numpy()),
                         "monotonic_valid": mono_va,
                         "min_bin_share": float(nm["share"].min()) if len(nm) else np.nan})
    return pd.DataFrame(rows)
