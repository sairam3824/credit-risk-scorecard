"""Scorecard feature selection.

Sequential, documented filters; every candidate ends with a status and a reason:

1. Policy        – identifiers, protected attributes and process artefacts are excluded.
2. Missingness   – > MAX_MISSING_SHARE missing in training -> excluded.
3. Predictive power – IV < IV_MIN -> excluded as weak. IV > IV_LEAKAGE_FLAG is *flagged* for
                   a leakage review, not removed automatically.
   Scorecard-only exclusions (duplicated DAYS_* columns, opaque external-score combinations)
   are applied at this stage too, see config.SCORECARD_ONLY_EXCLUDE.
4. Correlation   – among WoE variables with |r| > CORR_THRESHOLD, the higher-IV variable is
                   kept (greedy, IV order).
5. VIF           – iteratively drop the variable with the highest VIF above VIF_THRESHOLD.
6. Stepwise      – IV-ordered forward selection with statsmodels: a variable enters only if
                   it improves AIC by ≥ MIN_AIC_GAIN, is significant (p < P_VALUE_THRESHOLD)
                   and every coefficient keeps the expected negative sign (WoE = ln(G/B) so
                   higher WoE must lower the PD).
7. Parsimony     – if more than MAX_MODEL_FEATURES entered, the variable with the smallest
                   |z| is removed and the model refitted until the cap is met.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config

log = config.get_logger(__name__)


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    Xc = sm.add_constant(X.astype("float64"), has_constant="add")
    vals = [variance_inflation_factor(Xc.values, i + 1) for i in range(X.shape[1])]
    return pd.DataFrame({"feature": X.columns, "vif": vals}).sort_values("vif", ascending=False)


def correlation_filter(woe: pd.DataFrame, iv: pd.Series, threshold: float = config.CORR_THRESHOLD
                       ) -> tuple[list[str], dict[str, str]]:
    """Greedy IV-ordered filter on |Pearson| between WoE columns.

    Returns kept features and {dropped_feature: reason}.
    """
    order = iv.sort_values(ascending=False).index.tolist()
    corr = woe[[f"{f}_WOE" for f in order]].corr().abs()
    kept, dropped = [], {}
    for f in order:
        clash = [k for k in kept if corr.loc[f"{f}_WOE", f"{k}_WOE"] > threshold]
        if clash:
            k = clash[0]
            dropped[f] = (f"|r|={corr.loc[f'{f}_WOE', f'{k}_WOE']:.2f} with {k} "
                          f"(IV {iv[k]:.3f} ≥ {iv[f]:.3f})")
        else:
            kept.append(f)
    return kept, dropped


def vif_filter(woe: pd.DataFrame, features: list[str], iv: pd.Series,
               threshold: float = config.VIF_THRESHOLD) -> tuple[list[str], dict[str, str]]:
    feats, dropped = list(features), {}
    while len(feats) > 2:
        v = compute_vif(woe[[f"{f}_WOE" for f in feats]])
        top = v.iloc[0]
        if top["vif"] <= threshold:
            break
        f = top["feature"].removesuffix("_WOE")
        feats.remove(f)
        dropped[f] = f"VIF {top['vif']:.1f} > {threshold}"
    return feats, dropped


def _fit(woe: pd.DataFrame, y: np.ndarray, feats: list[str]):
    X = sm.add_constant(woe[[f"{f}_WOE" for f in feats]].astype("float64"), has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.Logit(y, X).fit(disp=0, maxiter=200)


def stepwise_forward(woe: pd.DataFrame, y, candidates: list[str],
                     p_threshold: float = config.P_VALUE_THRESHOLD,
                     max_features: int = config.MAX_MODEL_FEATURES,
                     min_aic_gain: float = config.MIN_AIC_GAIN
                     ) -> tuple[list[str], dict[str, str], pd.DataFrame]:
    """IV-ordered forward selection with significance and sign constraints."""
    y = np.asarray(y, dtype="float64")
    selected: list[str] = []
    dropped: dict[str, str] = {}
    history = []
    base_aic = _fit(woe, y, []).aic   # intercept-only model
    for f in candidates:
        res = _fit(woe, y, selected + [f])
        coefs = res.params.drop("const")
        pvals = res.pvalues.drop("const")
        gain = base_aic - res.aic
        if gain < min_aic_gain:
            dropped[f] = f"AIC gain {gain:.1f} < {min_aic_gain} (no incremental information)"
        elif (coefs > 0).any():
            bad = [c.removesuffix("_WOE") for c in coefs[coefs > 0].index]
            dropped[f] = f"Entering would give counter-intuitive positive sign(s): {bad}"
        elif (pvals > p_threshold).any():
            bad = [c.removesuffix("_WOE") for c in pvals[pvals > p_threshold].index]
            dropped[f] = f"Entering makes {bad} insignificant (p > {p_threshold})"
        else:
            selected.append(f)
            history.append({"step": len(selected), "added": f, "aic": res.aic,
                            "aic_gain": gain, "pseudo_r2": res.prsquared})
            base_aic = res.aic
    # parsimony: remove the weakest variable (smallest |z|) until the cap is met
    while len(selected) > max_features:
        res = _fit(woe, y, selected)
        z = res.tvalues.drop("const").abs()
        weakest = z.idxmin().removesuffix("_WOE")
        selected.remove(weakest)
        dropped[weakest] = (f"Removed for parsimony (cap {max_features}): weakest |z| = {z.min():.1f}")
        history.append({"step": len(history) + 1, "added": f"(removed) {weakest}", "aic": np.nan,
                        "aic_gain": np.nan, "pseudo_r2": np.nan})
    # final sign/significance re-check after pruning
    while selected:
        res = _fit(woe, y, selected)
        pv = res.pvalues.drop("const")
        co = res.params.drop("const")
        bad = pv[(pv > p_threshold) | (co > 0)]
        if bad.empty:
            break
        f = bad.idxmax().removesuffix("_WOE")
        selected.remove(f)
        dropped[f] = "Removed after pruning: insignificant or wrong sign in final model"
    return selected, dropped, pd.DataFrame(history)


def select_features(woe_tr: pd.DataFrame, y_tr, iv_table: pd.DataFrame,
                    missing_share: pd.Series) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Run all selection steps. Returns (final features, decision report, stepwise history)."""
    iv = iv_table.set_index("feature")["iv"]
    decisions = {f: ("candidate", "") for f in iv.index}

    def drop(fs: dict[str, str], stage: str):
        for f, r in fs.items():
            decisions[f] = (f"excluded – {stage}", r)

    pol = {f: "Policy exclusion (identifier / protected / process artefact)"
           for f in iv.index if f in config.EXCLUDE_FROM_MODEL}
    drop(pol, "policy")
    cand = [f for f in iv.index if f not in pol]

    sc_only = {f: config.SCORECARD_ONLY_EXCLUDE[f] for f in cand if f in config.SCORECARD_ONLY_EXCLUDE}
    drop(sc_only, "redundant / interpretability")
    cand = [f for f in cand if f not in sc_only]

    miss = {f: f"{100 * missing_share.get(f, 0):.1f}% missing" for f in cand
            if missing_share.get(f, 0) > config.MAX_MISSING_SHARE}
    drop(miss, "missingness")
    cand = [f for f in cand if f not in miss]

    weak = {f: f"IV {iv[f]:.4f} < {config.IV_MIN}" for f in cand if iv[f] < config.IV_MIN}
    drop(weak, "predictive power")
    cand = [f for f in cand if f not in weak]

    kept, corr_drop = correlation_filter(woe_tr, iv[cand])
    drop(corr_drop, "correlation")
    kept, vif_drop = vif_filter(woe_tr, kept, iv)
    drop(vif_drop, "multicollinearity (VIF)")

    ordered = iv[kept].sort_values(ascending=False).index.tolist()
    final, step_drop, history = stepwise_forward(woe_tr, y_tr, ordered)
    drop(step_drop, "stepwise / significance")
    for f in final:
        note = "Retained: significant, correct sign, low collinearity"
        if iv[f] > config.IV_LEAKAGE_FLAG:
            note += f"; IV {iv[f]:.3f} > {config.IV_LEAKAGE_FLAG} reviewed – see leakage note"
        decisions[f] = ("SELECTED", note)

    rep = pd.DataFrame([{"feature": f, "iv": iv[f], "missing_pct": 100 * missing_share.get(f, 0),
                         "status": s, "reason": r} for f, (s, r) in decisions.items()])
    rep["status_order"] = rep["status"].map(lambda s: 0 if s == "SELECTED" else 1)
    rep = rep.sort_values(["status_order", "iv"], ascending=[True, False]).drop(columns="status_order")
    log.info("Feature selection: %d candidates -> %d selected", len(iv), len(final))
    return final, rep.reset_index(drop=True), history
