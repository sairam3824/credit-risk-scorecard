"""Tests for evaluation metrics, PSI and cut-off calculations."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src import cutoff_strategy as cs
from src import model_evaluation as me
from src import stability as st


@pytest.fixture(scope="module")
def yp():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.1, 20_000)
    p = np.clip(0.1 + 0.15 * (y - 0.1) + rng.normal(0, 0.08, len(y)), 0.001, 0.999)
    return y, p


def test_gini(yp):
    y, p = yp
    assert me.gini(y, p) == pytest.approx(2 * roc_auc_score(y, p) - 1)


def test_ks_matches_scipy(yp):
    y, p = yp
    ks, _ = me.ks_statistic(y, p)
    ref = ks_2samp(p[y == 1], p[y == 0]).statistic
    assert ks == pytest.approx(ref, abs=1e-9)


def test_ks_table_cumulative(yp):
    y, p = yp
    t = me.ks_table(y, p)
    assert t["n"].sum() == len(y)
    assert t["cum_bad_pct"].iloc[-1] == pytest.approx(1.0)
    assert t["bad_rate"].iloc[0] > t["bad_rate"].iloc[-1]     # decile 1 = riskiest


def test_psi_zero_for_identical_and_positive_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=50_000)
    assert st.psi_numeric(a, a) == pytest.approx(0.0, abs=1e-12)
    assert st.psi_numeric(a, rng.normal(size=50_000)) < 0.01
    assert st.psi_numeric(a, rng.normal(0.5, 1, 50_000)) > 0.10
    assert st.psi_label(0.05) == "Stable" and st.psi_label(0.2) == "Moderate shift"
    assert st.psi_label(0.3) == "Significant shift"


def test_psi_handles_missing_and_categories():
    e = pd.Series([1.0, 2, 3, np.nan] * 1000)
    a = pd.Series([1.0, 2, 3, 3] * 1000)
    assert st.psi_numeric(e, a) > 0
    assert st.psi_categorical(pd.Series(list("aabb")), pd.Series(list("aabb"))) == pytest.approx(0)


def test_cutoff_metrics_consistency(yp):
    y, p = yp
    m = cs.cutoff_metrics(y, p, 0.12)
    assert m["approved_good"] + m["approved_bad"] == m["approved_n"]
    assert m["approval_rate"] + m["rejection_rate"] == pytest.approx(1)
    assert m["false_approval_rate"] + m["bad_rejection_rate"] == pytest.approx(1)
    assert m["good_approval_rate"] + m["false_rejection_rate"] == pytest.approx(1)


def test_decision_bands():
    d = cs.decision_bands([0.01, 0.1, 0.5], approve_below=0.05, reject_above=0.2)
    assert list(d) == ["APPROVE", "MANUAL REVIEW", "REJECT"]


def test_proxy_optimum_near_break_even():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.001, 0.6, 200_000)
    y = rng.binomial(1, p)                      # perfectly calibrated PDs
    c = cs.optimal_cutoff_proxy(y, p, cost_ratio=5)
    assert abs(c - 1 / 6) < 0.03
