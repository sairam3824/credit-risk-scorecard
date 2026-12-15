"""Tests for the scorecard scaling and points calculation."""
import numpy as np
import pandas as pd
import pytest

from src.scorecard import Scorecard, fit_logit
from src.woe_binning import WoEBinner


@pytest.fixture(scope="module")
def card():
    rng = np.random.default_rng(1)
    n = 30_000
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "c": pd.Categorical(rng.choice(list("PQRS"), size=n))})
    eff = X["c"].map({"P": 0.0, "Q": 0.4, "R": 0.8, "S": -0.4}).astype(float)
    p = 1 / (1 + np.exp(-(-2.4 + 0.9 * X["a"] - 0.6 * X["b"] + eff)))
    y = pd.Series(rng.binomial(1, p))
    feats = ["a", "b", "c"]
    b = WoEBinner().fit(X, y, feats)
    res = fit_logit(b.transform(X, feats), y, feats)
    return Scorecard.from_logit(res, b, feats, base_score=600, base_odds=50, pdo=20), X, res


def test_factor_and_offset():
    sc = Scorecard(binner=None, features=[], intercept=0, coefs={}, base_score=600, base_odds=50, pdo=20)
    assert sc.factor == pytest.approx(20 / np.log(2))
    assert sc.offset == pytest.approx(600 - 20 / np.log(2) * np.log(50))
    # base odds map exactly to base score, doubling the odds adds PDO points
    assert sc.pd_to_score(1 / 51) == pytest.approx(600)
    assert sc.pd_to_score(1 / 101) == pytest.approx(620, abs=0.2)


def test_points_reproduce_logit(card):
    sc, X, res = card
    v = sc.verify(X)
    assert v["max_abs_logodds_diff_exact"] < 1e-9
    assert v["max_abs_pd_diff_exact"] < 1e-9
    assert v["max_abs_score_diff_rounding"] <= v["rounding_bound_points"]


def test_model_pd_equals_statsmodels(card):
    sc, X, res = card
    w = sc.binner.transform(X, sc.features)
    Xm = np.column_stack([np.ones(len(X)), w.to_numpy()])
    np.testing.assert_allclose(sc.predict_pd(X), res.predict(Xm), atol=1e-12)


def test_score_pd_roundtrip(card):
    sc, _, _ = card
    p = np.array([0.01, 0.05, 0.2, 0.6])
    np.testing.assert_allclose(sc.score_to_pd(sc.pd_to_score(p)), p)


def test_higher_score_means_lower_risk(card):
    sc, X, _ = card
    s = sc.score(X, exact=True)
    pdv = sc.predict_pd(X)
    from scipy.stats import spearmanr
    assert spearmanr(s, pdv).statistic == pytest.approx(-1.0)   # strictly inverse ranking
    # within a characteristic, higher WoE gets more points (coefficients negative)
    for f in sc.features:
        t = sc.points_table[sc.points_table["feature"] == f].sort_values("woe")
        assert t["points_exact"].is_monotonic_increasing
        assert sc.coefs[f] < 0


def test_breakdown_sums_to_score(card):
    sc, X, _ = card
    bd = sc.points_breakdown(X.head(50))
    np.testing.assert_allclose(bd.drop(columns="SCORE").sum(axis=1), bd["SCORE"])
