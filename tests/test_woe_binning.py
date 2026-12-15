"""Tests for WoE/IV calculations and the binning framework."""
import numpy as np
import pandas as pd
import pytest

from src.woe_binning import WoEBinner, is_monotonic, woe_iv_from_counts


def _synthetic(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-2.5 + 1.2 * x)))          # risk increases with x
    y = rng.binomial(1, p)
    x_miss = x.copy()
    x_miss[rng.random(n) < 0.1] = np.nan
    cat = rng.choice(list("ABCDE"), size=n, p=[0.4, 0.3, 0.2, 0.095, 0.005])
    return pd.DataFrame({"x": x, "x_miss": x_miss, "cat": pd.Categorical(cat)}), pd.Series(y)


def test_woe_iv_formula_matches_manual():
    good, bad = np.array([400, 300, 300]), np.array([20, 30, 50])
    woe, iv = woe_iv_from_counts(good, bad, smoothing=0.0)
    dg, db = good / good.sum(), bad / bad.sum()
    np.testing.assert_allclose(woe, np.log(dg / db))
    np.testing.assert_allclose(iv, (dg - db) * np.log(dg / db))
    assert (iv >= 0).all()


def test_smoothing_prevents_infinite_woe():
    woe, iv = woe_iv_from_counts(np.array([100, 50]), np.array([0, 10]))
    assert np.isfinite(woe).all() and np.isfinite(iv).all()


def test_monotonic_binning_and_direction():
    X, y = _synthetic()
    b = WoEBinner().fit(X, y, ["x"])
    t = b.bins_["x"].table
    assert is_monotonic(t["woe"].to_numpy())
    # risk increases with x -> WoE (= ln G/B) must decrease
    assert t["woe"].iloc[0] > t["woe"].iloc[-1]
    assert t["share"].min() >= 0.05 - 1e-9
    assert len(t) <= 8
    assert b.bins_["x"].iv > 0.1


def test_missing_values_get_own_bin():
    X, y = _synthetic()
    b = WoEBinner().fit(X, y, ["x_miss"])
    fb = b.bins_["x_miss"]
    assert fb.missing_own_bin
    assert "MISSING" in fb.table["label"].tolist()
    w = b.transform(pd.DataFrame({"x_miss": [np.nan]}), ["x_miss"])
    assert w.iloc[0, 0] == pytest.approx(fb.woe[fb.missing_bin])


def test_categorical_rare_and_unseen_categories():
    X, y = _synthetic()
    b = WoEBinner().fit(X, y, ["cat"])
    fb = b.bins_["cat"]
    assert "OTHER" in fb.cat_groups                    # 'E' (0.5%) pooled
    assert fb.cat_groups["E"] == fb.cat_groups["OTHER"]
    w = b.transform(pd.DataFrame({"cat": ["ZZZ_unseen"]}), ["cat"])
    assert w.iloc[0, 0] == pytest.approx(fb.woe[fb.cat_groups["OTHER"]])


def test_transform_is_consistent_with_training_table():
    X, y = _synthetic()
    b = WoEBinner().fit(X, y, ["x"])
    w = b.transform(X, ["x"])["x_WOE"]
    idx = b.bins_["x"].bin_index(X["x"])
    np.testing.assert_allclose(w.to_numpy(), b.bins_["x"].woe[idx])
    # counts in the table equal the assignment counts
    np.testing.assert_array_equal(np.bincount(idx), b.bins_["x"].table["count"].to_numpy())


def test_rejects_non_binary_target():
    X, _ = _synthetic(200)
    with pytest.raises(ValueError):
        WoEBinner().fit(X, pd.Series(np.arange(200) % 3), ["x"])
