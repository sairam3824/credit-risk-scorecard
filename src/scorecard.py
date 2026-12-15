"""Logistic regression on WoE variables and its conversion to a points-based scorecard.

Model:  logit(PD) = ln(bad/good odds) = b0 + Σ_j b_j * WoE_j
Scaling (higher score = lower risk):
    Score   = Offset + Factor * ln(good:bad odds) = Offset - Factor * logit(PD)
    Factor  = PDO / ln 2
    Offset  = BASE_SCORE - Factor * ln(BASE_ODDS)
Points for attribute (bin) i of characteristic j, with the intercept spread evenly over
the n characteristics:
    points_ij = -(b_j * WoE_ij + b0 / n) * Factor + Offset / n
so that Σ_j points_ij(x) equals the unrounded score exactly; rounding each attribute to an
integer changes the total by at most n/2 points.
"""
from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config
from .feature_selection import compute_vif
from .woe_binning import WoEBinner

log = config.get_logger(__name__)


def fit_logit(woe: pd.DataFrame, y, features: list[str]):
    """Unregularised maximum-likelihood logistic regression (statsmodels)."""
    X = sm.add_constant(woe[[f"{f}_WOE" for f in features]].astype("float64"), has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.Logit(np.asarray(y, dtype="float64"), X).fit(disp=0, maxiter=200)
    return res


def coefficient_table(res, woe: pd.DataFrame | None = None) -> pd.DataFrame:
    ci = res.conf_int()
    t = pd.DataFrame({"coef": res.params, "std_err": res.bse, "z": res.tvalues,
                      "p_value": res.pvalues, "ci_lower": ci[0], "ci_upper": ci[1]})
    t["odds_ratio"] = np.exp(t["coef"])
    t["or_ci_lower"] = np.exp(t["ci_lower"])
    t["or_ci_upper"] = np.exp(t["ci_upper"])
    t["expected_sign_ok"] = np.where(t.index == "const", True, t["coef"] < 0)
    if woe is not None:
        feats = [c for c in t.index if c != "const"]
        vif = compute_vif(woe[feats]).set_index("feature")["vif"]
        t["vif"] = vif.reindex(t.index)
    t.index.name = "variable"
    return t.reset_index()


def model_fit_statistics(res) -> dict:
    return {"n_obs": int(res.nobs), "n_features": int(res.df_model), "log_likelihood": res.llf,
            "null_log_likelihood": res.llnull, "lr_chi2": res.llr, "lr_p_value": res.llr_pvalue,
            "mcfadden_pseudo_r2": res.prsquared, "aic": res.aic, "bic": res.bic,
            "converged": bool(res.mle_retvals.get("converged", True))}


@dataclass
class Scorecard:
    """Points-based scorecard derived from a WoE logistic regression."""
    binner: WoEBinner
    features: list[str]
    intercept: float
    coefs: dict[str, float]
    base_score: float = config.BASE_SCORE
    base_odds: float = config.BASE_ODDS
    pdo: float = config.PDO
    points_table: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    @classmethod
    def from_logit(cls, res, binner: WoEBinner, features: list[str], **kw) -> "Scorecard":
        coefs = {f: float(res.params[f"{f}_WOE"]) for f in features}
        sc = cls(binner=binner, features=features, intercept=float(res.params["const"]),
                 coefs=coefs, **kw)
        sc.points_table = sc._build_points_table()
        return sc

    def _build_points_table(self) -> pd.DataFrame:
        n = len(self.features)
        rows = []
        for f in self.features:
            t = self.binner.bins_[f].table
            b = self.coefs[f]
            for _, r in t.iterrows():
                pts = -(b * r["woe"] + self.intercept / n) * self.factor + self.offset / n
                rows.append({"feature": f, "bin": int(r["bin"]), "attribute": r["label"],
                             "count": int(r["count"]), "share": r["share"],
                             "bad_rate": r["bad_rate"], "woe": r["woe"], "coef": b,
                             "points_exact": pts, "points": int(np.round(pts))})
        return pd.DataFrame(rows)

    # -------------------------------------------------------------- scoring
    def _points_matrix(self, X: pd.DataFrame, exact: bool) -> pd.DataFrame:
        col = "points_exact" if exact else "points"
        out = {}
        n = len(self.features)
        for f in self.features:
            fb = self.binner.bins_[f]
            idx = fb.bin_index(X[f])
            pts = self.points_table.loc[self.points_table["feature"] == f, col].to_numpy()
            # unseen/neutral bin (-1): WoE 0 -> only the intercept share
            neutral = -(self.intercept / n) * self.factor + self.offset / n
            neutral = neutral if exact else np.round(neutral)
            out[f"{f}_PTS"] = np.where(idx >= 0, pts[np.clip(idx, 0, None)], neutral)
        return pd.DataFrame(out, index=X.index)

    def points_breakdown(self, X: pd.DataFrame, exact: bool = False) -> pd.DataFrame:
        """Applicant-level points per characteristic plus total score."""
        pm = self._points_matrix(X, exact)
        pm["SCORE"] = pm.sum(axis=1)
        return pm

    def score(self, X: pd.DataFrame, exact: bool = False) -> np.ndarray:
        return self._points_matrix(X, exact).sum(axis=1).to_numpy()

    def log_odds_bad(self, X: pd.DataFrame) -> np.ndarray:
        """Model log-odds of bad: b0 + Σ b_j WoE_j."""
        woe = self.binner.transform(X, self.features)
        return self.intercept + sum(self.coefs[f] * woe[f"{f}_WOE"].to_numpy() for f in self.features)

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds_bad(X)))

    def score_to_pd(self, score) -> np.ndarray:
        """Invert the scaling: PD = 1 / (1 + exp((score - Offset) / Factor))."""
        return 1.0 / (1.0 + np.exp((np.asarray(score, dtype="float64") - self.offset) / self.factor))

    def pd_to_score(self, pd_) -> np.ndarray:
        p = np.asarray(pd_, dtype="float64")
        return self.offset + self.factor * np.log((1 - p) / p)

    def verify(self, X: pd.DataFrame) -> dict:
        """Check that points reproduce the logistic regression log-odds and PDs."""
        lo = self.log_odds_bad(X)
        s_exact = self.score(X, exact=True)
        s_round = self.score(X, exact=False)
        lo_from_score = (self.offset - s_exact) / self.factor
        p_model = 1 / (1 + np.exp(-lo))
        return {"max_abs_logodds_diff_exact": float(np.max(np.abs(lo - lo_from_score))),
                "max_abs_pd_diff_exact": float(np.max(np.abs(p_model - self.score_to_pd(s_exact)))),
                "max_abs_score_diff_rounding": float(np.max(np.abs(s_exact - s_round))),
                "max_abs_pd_diff_rounding": float(np.max(np.abs(p_model - self.score_to_pd(s_round)))),
                "rounding_bound_points": len(self.features) / 2}

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "Scorecard":
        with open(path, "rb") as fh:
            return pickle.load(fh)


def risk_bands(scores: np.ndarray, y=None, edges: list[float] | None = None,
               labels: list[str] | None = None) -> pd.DataFrame:
    """Summarise a population by score band (default: 7 bands A (best) .. G (worst))."""
    edges = edges or [-np.inf, 500, 520, 540, 560, 580, 600, np.inf]
    labels = labels or list("GFEDCBA")
    band = pd.cut(scores, bins=edges, labels=labels, right=False)
    df = pd.DataFrame({"band": band, "score": scores})
    if y is not None:
        df["y"] = np.asarray(y)
    agg = {"n": ("score", "size"), "score_min": ("score", "min"), "score_max": ("score", "max")}
    if y is not None:
        agg["bad"] = ("y", "sum")
    g = df.groupby("band", observed=False).agg(**agg)
    g["share"] = g["n"] / g["n"].sum()
    if y is not None:
        g["bad_rate"] = g["bad"] / g["n"]
    return g.iloc[::-1].reset_index()
