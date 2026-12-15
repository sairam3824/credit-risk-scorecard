"""Presentation-quality matplotlib/seaborn charts, saved to reports/figures.

Colour is assigned by role, in a fixed order (never cycled):
  slot 1 blue  -> Good applicants / logistic scorecard
  slot 2 orange-> Bad applicants / XGBoost challenger
  slot 3 aqua  -> third series (e.g. random / reference)
Sequential magnitude uses one blue ramp; diverging uses blue <-> red with a grey midpoint.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED, GREY = "#ec4647", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f59a9a", "#c42f30"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": TEXT2, "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "axes.axisbelow": True,
})


def _save(fig, name: str) -> Path:
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _pct(ax, axis="y"):
    from matplotlib.ticker import PercentFormatter
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0, decimals=0))


# ------------------------------------------------------------------ data understanding / EDA
def target_distribution(y: pd.Series, name="01_target_distribution"):
    vc = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(["Repaid (0)", "Payment difficulties (1)"], vc.values, color=[BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / vc.sum():.1%})", ha="center",
                va="bottom", color=TEXT, fontsize=9)
    ax.set_ylabel("Applicants")
    ax.set_ylim(0, vc.max() * 1.2)
    ax.set_title("Target distribution – application_train")
    return _save(fig, name)


def missing_bar(miss_pct: pd.Series, top: int = 40, name="01_missing_values_top"):
    s = miss_pct.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(s) + 1))
    ax.barh(s.index, s.values / 100, color=BLUE, height=0.7)
    _pct(ax, "x")
    ax.set_xlabel("Share missing")
    ax.set_title(f"Top {len(s)} columns by missing share – application_train")
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, name)


def missing_heatmap(df: pd.DataFrame, n_rows: int = 600, name="01_missing_heatmap"):
    cols = df.columns[df.isna().any()]
    sample = df[cols].sample(min(n_rows, len(df)), random_state=config.RANDOM_SEED)
    order = sample.isna().mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(sample[order].isna().T, cbar=False, cmap=["#f4f4f4", BLUE], ax=ax,
                xticklabels=False, yticklabels=True)
    ax.tick_params(axis="y", labelsize=4.5)
    ax.set_xlabel(f"{len(sample)} sampled applicants (blue = missing)")
    ax.set_title("Missing-value pattern – application_train (columns with any missing)")
    return _save(fig, name)


def default_rate_by_category(df: pd.DataFrame, col: str, target=config.TARGET, top: int = 15,
                             name: str | None = None):
    g = df.groupby(df[col].astype("object").fillna("MISSING"), observed=True)[target] \
        .agg(["mean", "size"]).sort_values("size", ascending=False).head(top).sort_values("mean")
    base = df[target].mean()
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(g) + 1.2))
    ax.barh(g.index.astype(str), g["mean"], color=BLUE, height=0.65)
    ax.axvline(base, color=ORANGE, lw=1.5, ls="--", label=f"Portfolio default rate {base:.1%}")
    for i, (r, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(r, i, f"  {r:.1%}  (n={n:,})", va="center", fontsize=7.5, color=TEXT2)
    _pct(ax, "x")
    ax.set_xlim(0, g["mean"].max() * 1.45)
    ax.set_xlabel("Default rate")
    ax.set_title(f"Default rate by {col}")
    ax.legend(loc="lower right", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    return _save(fig, name or f"02_default_rate_{col}")


def numeric_by_target(df: pd.DataFrame, cols: list[str], target=config.TARGET, name="02_numeric_by_target"):
    n = len(cols)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.0 * nrow))
    for ax, c in zip(np.ravel(axes), cols):
        s = df[[c, target]].dropna()
        lo, hi = s[c].quantile([0.01, 0.99])
        s = s[(s[c] >= lo) & (s[c] <= hi)]
        for t, colr, lab in ((0, BLUE, "Repaid"), (1, ORANGE, "Difficulties")):
            sns.kdeplot(s.loc[s[target] == t, c], ax=ax, color=colr, label=lab, fill=True,
                        alpha=0.15, linewidth=1.6, common_norm=False, warn_singular=False)
        ax.set_title(c, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_yticks([])
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    np.ravel(axes)[0].legend(fontsize=8)
    fig.suptitle("Distributions by outcome (1st–99th percentile)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


def correlation_heatmap(df: pd.DataFrame, cols: list[str], name="02_correlation_heatmap"):
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(0.42 * len(cols) + 3, 0.42 * len(cols) + 2))
    sns.heatmap(corr, cmap=DIV, vmin=-1, vmax=1, center=0, square=True, ax=ax,
                cbar_kws={"shrink": 0.6, "label": "Spearman ρ"}, linewidths=0.4, linecolor="white")
    ax.tick_params(labelsize=7)
    ax.set_title("Spearman correlation – key application & behavioural features")
    return _save(fig, name)


def risk_segmentation(df: pd.DataFrame, cols: list[str], target=config.TARGET, q: int = 10,
                      name="02_risk_segmentation"):
    n = len(cols)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.0 * nrow), sharey=True)
    base = df[target].mean()
    for ax, c in zip(np.ravel(axes), cols):
        s = df[[c, target]].dropna()
        bins = pd.qcut(s[c].rank(method="first"), q, labels=range(1, q + 1))
        r = s.groupby(bins, observed=True)[target].mean()
        ax.bar(r.index.astype(int), r.values, color=BLUE, width=0.72)
        ax.axhline(base, color=ORANGE, lw=1.2, ls="--")
        ax.set_title(c, fontsize=10)
        ax.set_xticks(range(1, q + 1))
        ax.set_xlabel("Decile (low → high value)", fontsize=8)
        _pct(ax)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle(f"Default rate by decile (dashed = portfolio {base:.1%})", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


def credit_income_plot(df: pd.DataFrame, target=config.TARGET, name="02_credit_income"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, c, lab in zip(axes, ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"],
                          ["Annual income", "Credit amount", "Annuity"]):
        s = df[[c, target]].dropna()
        hi = s[c].quantile(0.99)
        s = s[s[c] <= hi]
        for t, colr, l2 in ((0, BLUE, "Repaid"), (1, ORANGE, "Difficulties")):
            ax.hist(s.loc[s[target] == t, c], bins=50, density=True, histtype="step", lw=1.8,
                    color=colr, label=l2)
        ax.set_title(lab)
        ax.set_yticks([])
        ax.ticklabel_format(axis="x", style="plain")
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    axes[0].legend(fontsize=8)
    fig.suptitle("Income, credit and annuity distributions (≤ 99th percentile)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


# ------------------------------------------------------------------ WoE / IV
def iv_ranking(iv: pd.DataFrame, top: int = 30, name="04_iv_ranking"):
    s = iv.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.25 * len(s) + 1.2))
    ax.barh(s["feature"], s["iv"], color=BLUE, height=0.7)
    for x, lab in ((0.02, "0.02"), (0.10, "0.10"), (0.30, "0.30"), (0.50, "0.50")):
        ax.axvline(x, color=GREY, lw=0.8, ls=":")
        ax.text(x, len(s) - 0.3, lab, fontsize=7, color=TEXT2, ha="center")
    ax.set_xlabel("Information Value (training data)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title(f"Top {len(s)} features by Information Value")
    return _save(fig, name)


def woe_bars(table: pd.DataFrame, feature: str, ax=None):
    t = table[table["feature"] == feature]
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 3.4))
    colors = [BLUE if w >= 0 else ORANGE for w in t["woe"]]
    ax.bar(range(len(t)), t["woe"], color=colors, width=0.7)
    ax.set_xticks(range(len(t)))
    labels = [lab if len(lab) < 28 else lab[:26] + "…" for lab in t["label"].astype(str)]
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.axhline(0, color=TEXT2, lw=0.8)
    for i, (w, br, sh) in enumerate(zip(t["woe"], t["bad_rate"], t["share"])):
        ax.text(i, w, f"{br:.1%}\n{sh:.0%}", ha="center", va="bottom" if w >= 0 else "top",
                fontsize=6.5, color=TEXT2)
    lo, hi = min(t["woe"].min(), 0), max(t["woe"].max(), 0)
    pad = 0.28 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(f"{feature}  (IV {t['iv_contrib'].sum():.3f})", fontsize=9.5, pad=8)
    ax.set_ylabel("WoE")
    if own:
        return _save(plt.gcf(), f"04_woe_{feature}")
    return None


def woe_grid(table: pd.DataFrame, features: list[str], name="04_woe_selected_features"):
    n = len(features)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.6 * nrow))
    for ax, f in zip(np.ravel(axes), features):
        woe_bars(table, f, ax=ax)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("WoE by bin for scorecard variables (labels: bad rate / population share; "
                 "blue = lower risk, orange = higher risk)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


# ------------------------------------------------------------------ scorecard
def score_distribution(scores, y, name="05_score_distribution"):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    s = pd.Series(scores)
    bins = np.arange(np.floor(s.min() / 5) * 5, np.ceil(s.max() / 5) * 5 + 5, 5)
    ax.hist(s[np.asarray(y) == 0], bins=bins, density=True, alpha=0.55, color=BLUE, label="Repaid (good)")
    ax.hist(s[np.asarray(y) == 1], bins=bins, density=True, alpha=0.55, color=ORANGE,
            label="Payment difficulties (bad)")
    ax.set_xlabel("Scorecard points (higher = lower risk)")
    ax.set_yticks([])
    ax.legend()
    ax.set_title("Score distribution by outcome – validation set")
    return _save(fig, name)


def band_default_rates(bands: pd.DataFrame, name="05_risk_bands"):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(bands["band"].astype(str), bands["bad_rate"], color=BLUE, width=0.6)
    for i, (r, sh) in enumerate(zip(bands["bad_rate"], bands["share"])):
        ax.text(i, r, f"{r:.1%}\n{sh:.0%} of pop.", ha="center", va="bottom", fontsize=8, color=TEXT2)
    _pct(ax)
    ax.set_ylim(0, bands["bad_rate"].max() * 1.3)
    ax.set_xlabel("Risk band (A = best)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Observed default rate by score band – validation set")
    return _save(fig, name)


# ------------------------------------------------------------------ validation
def roc_curves(curves: dict[str, dict], aucs: dict[str, float], name="07_roc_curve"):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for (m, c), col in zip(curves.items(), [BLUE, ORANGE]):
        ax.plot(c["fpr"], c["tpr"], color=col, label=f"{m}  AUC {aucs[m]:.3f} / Gini {2 * aucs[m] - 1:.3f}")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="Random")
    ax.set_xlabel("False positive rate (goods flagged)")
    ax.set_ylabel("True positive rate (bads caught)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("ROC curve – validation set")
    return _save(fig, name)


def ks_curve(y, p, model_name: str, name: str):
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p))
    ys = y[order]
    pop = np.arange(1, len(y) + 1) / len(y)
    cb = np.cumsum(ys) / ys.sum()
    cg = np.cumsum(1 - ys) / (1 - ys).sum()
    i = int(np.argmax(cb - cg))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(pop, cb, color=ORANGE, label="Cumulative bads")
    ax.plot(pop, cg, color=BLUE, label="Cumulative goods")
    ax.vlines(pop[i], cg[i], cb[i], color=TEXT, lw=1.2, ls="--")
    ax.text(pop[i] + 0.02, (cg[i] + cb[i]) / 2, f"KS = {cb[i] - cg[i]:.3f}\nat top {pop[i]:.0%}",
            fontsize=9)
    _pct(ax)
    _pct(ax, "x")
    ax.set_xlabel("Population ordered from highest to lowest PD")
    ax.legend(loc="lower right")
    ax.set_title(f"KS curve – {model_name} (validation)")
    return _save(fig, name)


def pr_curves(curves: dict[str, dict], base_rate: float, name="07_precision_recall"):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for (m, c), col in zip(curves.items(), [BLUE, ORANGE]):
        ax.plot(c["recall"], c["precision"], color=col, label=m)
    ax.axhline(base_rate, color=GREY, ls="--", lw=1, label=f"Base rate {base_rate:.1%}")
    ax.set_xlabel("Recall (share of bads caught)")
    ax.set_ylabel("Precision (bad rate among flagged)")
    ax.legend(fontsize=8)
    ax.set_title("Precision–recall curve – validation set")
    return _save(fig, name)


def calibration_plot(tables: dict[str, pd.DataFrame], name="07_calibration"):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    mx = 0
    for (m, t), col in zip(tables.items(), [BLUE, ORANGE]):
        ax.plot(t["predicted_pd"], t["observed_dr"], marker="o", ms=6, color=col, label=m)
        mx = max(mx, t["predicted_pd"].max(), t["observed_dr"].max())
    ax.plot([0, mx * 1.05], [0, mx * 1.05], color=GREY, ls="--", lw=1, label="Perfect calibration")
    _pct(ax)
    _pct(ax, "x")
    ax.set_xlabel("Mean predicted PD (decile)")
    ax.set_ylabel("Observed default rate")
    ax.legend(fontsize=8)
    ax.set_title("Calibration – validation set")
    return _save(fig, name)


def confusion_matrices(cms: dict[str, dict], name="07_confusion_matrix"):
    fig, axes = plt.subplots(1, len(cms), figsize=(5 * len(cms), 4))
    for ax, (m, d) in zip(np.ravel([axes]), cms.items()):
        mat = np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]])
        sns.heatmap(mat, annot=np.array([[f"{v:,}\n({v / mat.sum():.1%})" for v in r] for r in mat]),
                    fmt="", cmap=SEQ, cbar=False, ax=ax, linewidths=2, linecolor="white",
                    xticklabels=["Pred. good", "Pred. bad"], yticklabels=["Actual good", "Actual bad"])
        ax.set_title(f"{m}\nthreshold PD ≥ {d['threshold']:.3f}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


def lift_gains(tables: dict[str, pd.DataFrame], name="07_lift_gains"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for (m, t), col in zip(tables.items(), [BLUE, ORANGE]):
        x = np.r_[0, t["decile"].astype(int) / len(t)]
        axes[0].plot(x, np.r_[0, t["cum_bad_pct"]], marker="o", ms=5, color=col, label=m)
        axes[1].plot(t["decile"].astype(int), t["lift"], marker="o", ms=5, color=col, label=m)
    axes[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="Random")
    _pct(axes[0])
    _pct(axes[0], "x")
    axes[0].set_xlabel("Share of population (highest PD first)")
    axes[0].set_ylabel("Share of all bads captured")
    axes[0].set_title("Cumulative gains")
    axes[1].axhline(1, color=GREY, ls="--", lw=1)
    axes[1].set_xlabel("PD decile (1 = riskiest)")
    axes[1].set_ylabel("Lift (decile bad rate / average)")
    axes[1].set_xticks(range(1, 11))
    axes[1].set_title("Lift by decile")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, name)


# ------------------------------------------------------------------ XGBoost
def feature_importance(imp: pd.DataFrame, top: int = 25, name="06_xgb_feature_importance"):
    s = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(s) + 1.2))
    ax.barh(s["feature"], s["gain_share"], color=ORANGE, height=0.7)
    _pct(ax, "x")
    ax.set_xlabel("Share of total gain")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title(f"XGBoost – top {len(s)} features by total gain")
    return _save(fig, name)


def shap_bar(shap_df: pd.DataFrame, top: int = 25, name="06_xgb_shap_importance"):
    m = shap_df.drop(columns="BIAS").abs().mean().sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(m) + 1.2))
    ax.barh(m.index, m.values, color=ORANGE, height=0.7)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title(f"XGBoost – top {len(m)} features by mean |SHAP|")
    return _save(fig, name)


def shap_beeswarm(shap_df: pd.DataFrame, X: pd.DataFrame, top: int = 20, name="06_xgb_shap_summary"):
    """SHAP summary (beeswarm) – uses the shap library for rendering when available."""
    try:
        import shap
        cols = shap_df.drop(columns="BIAS").abs().mean().sort_values(ascending=False).head(top).index
        Xn = X[cols].copy()
        for c in Xn.columns:
            if not pd.api.types.is_numeric_dtype(Xn[c]):
                Xn[c] = Xn[c].cat.codes.replace(-1, np.nan)
        plt.figure()
        shap.summary_plot(shap_df[cols].to_numpy(), Xn, show=False, max_display=top,
                          plot_size=(9, 0.35 * top + 1.5))
        fig = plt.gcf()
        fig.axes[0].set_title("XGBoost – SHAP summary (validation sample)", loc="left",
                              fontweight="bold")
        return _save(fig, name)
    except Exception as exc:  # pragma: no cover - rendering fallback
        config.get_logger(__name__).warning("SHAP beeswarm failed (%s); bar chart only", exc)
        return None


# ------------------------------------------------------------------ stability / cut-off
def psi_bars(psi: pd.DataFrame, title: str, name: str):
    s = psi.sort_values("psi")
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(s) + 1.3))
    cols = [BLUE if v < 0.10 else (YELLOW if v < 0.25 else RED) for v in s["psi"]]
    ax.barh(s["variable"], s["psi"], color=cols, height=0.7)
    ax.axvline(0.10, color=GREY, ls=":", lw=1)
    ax.axvline(0.25, color=GREY, ls=":", lw=1)
    for i, v in enumerate(s["psi"]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=7, color=TEXT2)
    ax.set_xlabel("PSI  (dotted lines: 0.10 and 0.25 screening guidelines)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlim(0, max(0.3, s["psi"].max() * 1.25))
    ax.set_title(title)
    return _save(fig, name)


def score_shift(ref_scores, cmp_scores, labels=("Train", "Comparison"), name="09_score_shift"):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.linspace(min(np.min(ref_scores), np.min(cmp_scores)),
                       max(np.max(ref_scores), np.max(cmp_scores)), 60)
    ax.hist(ref_scores, bins=bins, density=True, histtype="step", lw=2, color=BLUE, label=labels[0])
    ax.hist(cmp_scores, bins=bins, density=True, histtype="step", lw=2, color=ORANGE, label=labels[1])
    ax.set_yticks([])
    ax.set_xlabel("Scorecard points")
    ax.legend()
    ax.set_title(f"Score distribution: {labels[0]} vs {labels[1]}")
    return _save(fig, name)


def cutoff_tradeoff(tbl: pd.DataFrame, chosen: dict[str, float] | None = None,
                    name="10_cutoff_tradeoff"):
    """Approval rate vs approved-portfolio bad rate (single y-axis: bad rate)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(tbl["approval_rate"], tbl["approved_bad_rate"], color=BLUE, marker="o", ms=4)
    for _, r in tbl.iloc[::4].iterrows():
        ax.annotate(f"PD<{r['pd_cutoff']:.2f}", (r["approval_rate"], r["approved_bad_rate"]),
                    textcoords="offset points", xytext=(-8, 8), fontsize=7, color=TEXT2)
    if chosen:
        for lab, (ar, br) in chosen.items():
            ax.scatter([ar], [br], s=70, color=ORANGE, zorder=5, edgecolor="white", linewidth=2)
            ax.annotate(lab, (ar, br), textcoords="offset points", xytext=(6, -14), fontsize=8.5,
                        color=TEXT)
    _pct(ax)
    _pct(ax, "x")
    ax.set_xlabel("Approval rate")
    ax.set_ylabel("Default rate among approved")
    ax.set_title("Cut-off trade-off: growth vs portfolio quality (validation)")
    return _save(fig, name)
