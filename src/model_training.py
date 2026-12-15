"""Model training: cross-validated WoE logistic regression and the XGBoost challenger.

Validation discipline
* The 30% stratified validation set is never used for fitting, binning, tuning or
  threshold selection – only for final evaluation.
* Cross-validation of the logistic scorecard re-fits the WoE binning inside each fold so
  the CV estimate is not optimistically biased by target information in the bins.
* Classification thresholds are tuned on out-of-fold (OOF) training predictions.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold

from . import config
from .scorecard import fit_logit
from .woe_binning import WoEBinner

log = config.get_logger(__name__)


# --------------------------------------------------------------------------------------
# logistic regression scorecard
# --------------------------------------------------------------------------------------
def logistic_cv(X: pd.DataFrame, y: pd.Series, features: list[str],
                n_folds: int = config.N_CV_FOLDS, seed: int = config.RANDOM_SEED
                ) -> tuple[pd.DataFrame, np.ndarray]:
    """Stratified K-fold CV of the full WoE + logit pipeline. Returns (fold metrics, OOF PD)."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    rows = []
    yv = y.to_numpy()
    for k, (tr, va) in enumerate(skf.split(X, yv), 1):
        b = WoEBinner().fit(X.iloc[tr], yv[tr], features)
        w_tr = b.transform(X.iloc[tr], features)
        w_va = b.transform(X.iloc[va], features)
        res = fit_logit(w_tr, yv[tr], features)
        Xv = np.column_stack([np.ones(len(va)), w_va.to_numpy()])
        p = 1 / (1 + np.exp(-Xv @ res.params.to_numpy()))
        oof[va] = p
        auc = roc_auc_score(yv[va], p)
        rows.append({"fold": k, "roc_auc": auc, "gini": 2 * auc - 1, "log_loss": log_loss(yv[va], p)})
        log.info("LR CV fold %d: AUC %.4f", k, auc)
    return pd.DataFrame(rows), oof


def regularisation_check(woe: pd.DataFrame, y, features: list[str]) -> pd.DataFrame:
    """Compare MLE coefficients with L2-regularised fits of decreasing C.

    If coefficients barely move, regularisation is unnecessary (large n, few WoE inputs).
    """
    X = woe[[f"{f}_WOE" for f in features]].to_numpy()
    res = fit_logit(woe, y, features)
    out = pd.DataFrame({"feature": features,
                        "mle": res.params.drop("const").to_numpy()})
    for C in (1.0, 0.01, 0.001):
        m = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")  # L2 (default)
        m.fit(X, np.asarray(y))
        out[f"l2_C={C}"] = m.coef_.ravel()
    return out


# --------------------------------------------------------------------------------------
# XGBoost challenger
# --------------------------------------------------------------------------------------
def prepare_xgb_frame(df: pd.DataFrame, features: list[str],
                      categories: dict[str, list[str]] | None = None
                      ) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Select features; categorical columns get fixed category levels learned on training data."""
    X = df[features].copy()
    learned = {} if categories is None else categories
    for c in features:
        if not pd.api.types.is_numeric_dtype(X[c]):
            if categories is None:
                learned[c] = sorted(X[c].dropna().astype(str).unique().tolist())
            # unseen levels / missing -> NaN (XGBoost learns a default direction for missing)
            X[c] = pd.Categorical(X[c].astype("object"), categories=learned[c])
        else:
            X[c] = X[c].astype("float32")
    return X, learned


XGB_BASE_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "max_cat_to_onehot": 1,
    "max_bin": 256,
    "seed": config.RANDOM_SEED,
    "nthread": 10,
}

XGB_SEARCH_SPACE = {
    "eta": [0.03, 0.05],
    "max_depth": [3, 4, 5, 6],
    "min_child_weight": [10, 50, 100, 200],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.3, 0.5, 0.7],
    "reg_lambda": [1, 5, 10, 20],
    "reg_alpha": [0, 1, 5],
    "gamma": [0, 1],
    "scale_pos_weight": [1.0, 3.0, 11.4],   # 11.4 ≈ good:bad ratio
}


def xgb_random_search(X: pd.DataFrame, y: pd.Series, n_iter: int = config.XGB_N_SEARCH_ITER,
                      n_folds: int = 3, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Random search with stratified K-fold CV and early stopping (xgboost.cv)."""
    dtrain = xgb.DMatrix(X, label=y.to_numpy(), enable_categorical=True)
    rows = []
    for i, params in enumerate(ParameterSampler(XGB_SEARCH_SPACE, n_iter=n_iter, random_state=seed)):
        p = {**XGB_BASE_PARAMS, **params}
        t0 = time.time()
        cv = xgb.cv(p, dtrain, num_boost_round=config.XGB_MAX_ROUNDS, nfold=n_folds,
                    stratified=True, early_stopping_rounds=config.XGB_EARLY_STOPPING,
                    seed=seed, verbose_eval=False)
        best = cv["test-auc-mean"].idxmax()
        rows.append({**params, "cv_auc": cv.loc[best, "test-auc-mean"],
                     "cv_auc_std": cv.loc[best, "test-auc-std"],
                     "train_auc": cv.loc[best, "train-auc-mean"], "best_rounds": int(best) + 1,
                     "minutes": round((time.time() - t0) / 60, 2)})
        log.info("XGB search %d/%d: AUC %.4f (%d rounds, %.1f min) %s", i + 1, n_iter,
                 rows[-1]["cv_auc"], rows[-1]["best_rounds"], rows[-1]["minutes"], params)
    return pd.DataFrame(rows).sort_values("cv_auc", ascending=False).reset_index(drop=True)


def xgb_oof_and_final(X: pd.DataFrame, y: pd.Series, params: dict,
                      n_folds: int = config.N_CV_FOLDS, seed: int = config.RANDOM_SEED
                      ) -> tuple[xgb.Booster, np.ndarray, pd.DataFrame, int]:
    """5-fold OOF predictions with early stopping, then a final model on all training data.

    The final number of boosting rounds is the mean best iteration across folds scaled by
    n/(n-1) to reflect the larger training set.
    """
    p = {**XGB_BASE_PARAMS, **params}
    yv = y.to_numpy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    rows, best_its = [], []
    for k, (tr, va) in enumerate(skf.split(X, yv), 1):
        dtr = xgb.DMatrix(X.iloc[tr], label=yv[tr], enable_categorical=True)
        dva = xgb.DMatrix(X.iloc[va], label=yv[va], enable_categorical=True)
        bst = xgb.train(p, dtr, num_boost_round=config.XGB_MAX_ROUNDS, evals=[(dva, "valid")],
                        early_stopping_rounds=config.XGB_EARLY_STOPPING, verbose_eval=False)
        oof[va] = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
        best_its.append(bst.best_iteration + 1)
        auc = roc_auc_score(yv[va], oof[va])
        rows.append({"fold": k, "roc_auc": auc, "gini": 2 * auc - 1,
                     "best_rounds": bst.best_iteration + 1})
        log.info("XGB OOF fold %d: AUC %.4f (%d rounds)", k, auc, bst.best_iteration + 1)
    n_rounds = int(np.mean(best_its) * n_folds / (n_folds - 1))
    dall = xgb.DMatrix(X, label=yv, enable_categorical=True)
    final = xgb.train(p, dall, num_boost_round=n_rounds, verbose_eval=False)
    return final, oof, pd.DataFrame(rows), n_rounds


class PlattCalibrator:
    """Logistic calibration of raw scores on the logit scale (fitted on OOF predictions).

    Needed when scale_pos_weight != 1, which inflates predicted probabilities.
    """

    def __init__(self):
        self.model = LogisticRegression(C=1e6, max_iter=1000)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype="float64"), 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self.model.fit(self._logit(p), np.asarray(y))
        return self

    def transform(self, p):
        return self.model.predict_proba(self._logit(p))[:, 1]


def xgb_importance(model: xgb.Booster) -> pd.DataFrame:
    gain = model.get_score(importance_type="total_gain")
    weight = model.get_score(importance_type="weight")
    df = pd.DataFrame({"feature": list(gain), "total_gain": list(gain.values())})
    df["splits"] = df["feature"].map(weight).fillna(0).astype(int)
    df["gain_share"] = df["total_gain"] / df["total_gain"].sum()
    return df.sort_values("total_gain", ascending=False).reset_index(drop=True)


def xgb_shap(model: xgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP contributions (log-odds scale) via XGBoost's native implementation."""
    d = xgb.DMatrix(X, enable_categorical=True)
    contrib = model.predict(d, pred_contribs=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X.index).assign(
        BIAS=contrib[:, -1])
