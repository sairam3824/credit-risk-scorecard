"""Generate the seven phase notebooks (run `python notebooks/build_notebooks.py`).

Notebooks are thin, readable walkthroughs: they import the tested `src` modules, re-run light
computations and display the artefacts written by `main.py`. Execute them afterwards with
`jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb`.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = """import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option("display.max_columns", 50); pd.set_option("display.width", 200)
from src import config
TABLES, FIGS, MODELS = config.TABLES_DIR, config.FIGURES_DIR, config.MODELS_DIR
def fig(name, width=900): display(Image(filename=str(FIGS / f"{name}.png"), width=width))
def table(name, n=None):
    df = pd.read_csv(TABLES / f"{name}.csv"); return df if n is None else df.head(n)
metrics = json.loads((MODELS / "metrics.json").read_text())"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    # cells starting with "# " or "MD:" are markdown, everything else is code
    n["cells"] = [nbf.v4.new_markdown_cell(c.removeprefix("MD:").lstrip())
                  if c.startswith(("# ", "MD:")) else nbf.v4.new_code_cell(c) for c in cells]
    return n


NOTEBOOKS = {
    "01_data_understanding.ipynb": [
        "# 01 – Data Understanding and Quality Assessment\n"
        "Loads every raw table (via the Parquet cache), profiles dimensions, memory, dtypes, missing values,"
        " duplicates, keys, relationships, the target, outliers and the temporal meaning of variables.",
        SETUP,
        "from src import data_loader as dl, data_validation as dv\n"
        "dl.check_raw_files()",
        "names = [n for n in config.RAW_FILES if n != 'columns_description']\n"
        "tables = dl.load_all(names)\n"
        "dv.table_overview(tables)",
        "MD: ## Data dictionary",
        "dic = dl.load_data_dictionary()\n"
        "dic[dic['Table'].str.contains('application')].head(15)",
        "MD: ## Primary keys and duplicates",
        "pd.DataFrame([dv.key_checks(n, df) for n, df in tables.items()])",
        "MD: ## Cross-table relationships",
        "dv.relationship_checks(tables)",
        "MD: ## Target distribution and class imbalance",
        "app = tables['application_train']\n"
        "display(dv.target_distribution(app)); dv.imbalance_summary(app)",
        "fig('01_target_distribution', 500)",
        "MD: ## Missing values",
        "dv.missing_profile(app).head(20)",
        "fig('01_missing_values_top', 700); fig('01_missing_heatmap')",
        "MD: ## Outliers and sentinel values",
        "dv.outlier_profile(app).head(12)",
        "MD: ## Temporal validity screen (DAYS_/MONTHS_ fields relative to application date)",
        "dv.temporal_leakage_screen(tables).query('rows_positive > 0')",
        "MD: ## Variables excluded from modelling",
        "dv.application_exclusion_list(app)",
        "MD: Full write-up: `reports/data_quality_report.md`.",
    ],
    "02_exploratory_data_analysis.ipynb": [
        "# 02 – Exploratory Data Analysis (credit-risk perspective)",
        SETUP,
        "lab = pd.concat([pd.read_parquet(config.PROCESSED_DIR / 'train.parquet'),\n"
        "                 pd.read_parquet(config.PROCESSED_DIR / 'valid.parquet')])\n"
        "print(f\"{len(lab):,} labelled applicants, default rate {lab.TARGET.mean():.2%}\")",
        "MD: ## Risk segments",
        "table('eda_segments')",
        "MD: ## Default rate by categorical characteristics",
        "table('eda_categorical_spread')",
        "for c in ['NAME_INCOME_TYPE','NAME_EDUCATION_TYPE','OCCUPATION_TYPE','NAME_CONTRACT_TYPE']: fig(f'02_default_rate_{c}', 650)",
        "MD: ## Numeric characteristics, credit & income, segmentation, correlation",
        "fig('02_numeric_by_target'); fig('02_credit_income'); fig('02_risk_segmentation'); fig('02_correlation_heatmap', 800)",
        "MD: ## Live check – loan-to-income ratio bands",
        "bands = pd.cut(lab['CREDIT_INCOME_RATIO'], [0, 1, 2, 3, 4, 5, 7, 10, np.inf])\n"
        "lab.groupby(bands, observed=True)['TARGET'].agg(['mean', 'size'])",
        "MD: Business implications are discussed in `reports/eda_report.md`.",
    ],
    "03_feature_engineering.ipynb": [
        "# 03 – Feature Engineering\n"
        "Historical tables are aggregated to one row per `SK_ID_CURR` before joining (`src/feature_engineering.py`).",
        SETUP,
        "from src.feature_engineering import build_feature_table, feature_catalogue\n"
        "df = build_feature_table(use_cache=True)   # set use_cache=False to rebuild (~30 s)\n"
        "print(df.shape); assert df[config.ID_COL].is_unique",
        "cat = feature_catalogue(df)\n"
        "cat.groupby('source').agg(n=('feature','size'), median_missing_pct=('missing_pct','median'))",
        "cat[cat.source != 'application'].head(40)",
        "MD: ## Sanity checks of a few engineered features",
        "df.loc[df.IS_TRAIN == 1, ['CREDIT_INCOME_RATIO','ANNUITY_INCOME_RATIO','CREDIT_TERM_MONTHS','AGE_YEARS',\n"
        "  'EMPLOYMENT_YEARS','BUREAU_N_ACCOUNTS','PREV_APPROVAL_RATIO','INST_LATE_SHARE','CC_UTILISATION_MEAN',\n"
        "  'POS_N_ACTIVE']].describe().T",
        "MD: ## Train / validation / test split",
        "metrics['features']",
    ],
    "04_woe_iv_analysis.ipynb": [
        "# 04 – Weight of Evidence and Information Value\n"
        "WoE = ln(%Good/%Bad) with smoothing; bins learned on training data only.",
        SETUP,
        "from src.woe_binning import WoEBinner\n"
        "binner = WoEBinner.load(MODELS / 'woe_binner.pkl')\n"
        "iv = binner.iv_table(); iv.head(25)",
        "iv['strength'].value_counts()",
        "fig('04_iv_ranking', 700)",
        "MD: ## Binning method comparison (internal hold-out of the training data)",
        "table('binning_method_summary')",
        "MD: ## Example binning tables",
        "for f in ['EXT_SOURCE_MEAN', 'EMPLOYMENT_YEARS', 'OCCUPATION_TYPE']:\n"
        "    display(binner.bins_[f].table[['label','count','share','bad_rate','woe','iv_contrib']])",
        "MD: ## Missing-bin exceptions to monotonicity",
        "table('woe_missing_bin_exceptions', 15)",
        "MD: ## Applying the fitted bins to validation data (no target used)",
        "va = pd.read_parquet(config.PROCESSED_DIR / 'valid.parquet')\n"
        "binner.transform(va.head(5), ['EXT_SOURCE_MEAN', 'EMPLOYMENT_YEARS', 'OCCUPATION_TYPE'])",
    ],
    "05_logistic_regression_scorecard.ipynb": [
        "# 05 – Logistic Regression Scorecard",
        SETUP,
        "from src.scorecard import Scorecard\n"
        "import statsmodels.api as sm\n"
        "sc = Scorecard.load(MODELS / 'scorecard.pkl')\n"
        "res = sm.load(str(MODELS / 'logit_statsmodels.pkl'))\n"
        "print(res.summary())",
        "MD: ## Coefficients, p-values, odds ratios, VIF",
        "table('lr_coefficients')",
        "MD: ## Feature selection outcome",
        "table('feature_selection_decisions').query('status == \"SELECTED\"')",
        "fig('04_woe_selected_features')",
        "MD: ## Scaling and points table",
        "print(f'Factor={sc.factor:.4f}  Offset={sc.offset:.4f}')\n"
        "sc.points_table.head(25)",
        "MD: ## Applicant-level score and verification against the model",
        "va = pd.read_parquet(config.PROCESSED_DIR / 'valid.parquet')\n"
        "ex = va.sample(5, random_state=1)\n"
        "bd = sc.points_breakdown(ex)\n"
        "bd['PD_from_score'] = sc.score_to_pd(bd['SCORE']); bd['PD_model'] = sc.predict_pd(ex); bd.T",
        "sc.verify(va)",
        "MD: ## Risk bands and score distribution",
        "table('risk_bands_valid')",
        "fig('05_score_distribution', 750); fig('05_risk_bands', 650)",
        "MD: ## Cross-validation and regularisation check",
        "display(table('lr_cv_folds')); table('lr_regularisation_check')",
    ],
    "06_xgboost_benchmark.ipynb": [
        "# 06 – XGBoost Challenger",
        SETUP,
        "import pickle, xgboost as xgb\n"
        "art = pickle.load(open(MODELS / 'xgb_artifacts.pkl', 'rb'))\n"
        "bst = xgb.Booster(); bst.load_model(str(MODELS / 'xgb_model.json'))\n"
        "art['params'], art['n_rounds'], len(art['features'])",
        "MD: ## Random search (stratified 3-fold CV, early stopping)",
        "table('xgb_search_results')",
        "MD: ## Out-of-fold performance",
        "table('xgb_oof_folds')",
        "MD: ## Feature importance and SHAP",
        "table('xgb_feature_importance', 20)",
        "fig('06_xgb_feature_importance', 700); fig('06_xgb_shap_importance', 700); fig('06_xgb_shap_summary', 750)",
        "MD: ## Explaining one applicant (TreeSHAP, log-odds contributions)",
        "shap_df = pd.read_parquet(MODELS / 'xgb_shap_valid_sample.parquet')\n"
        "row = shap_df.iloc[0].drop('BIAS')\n"
        "row.reindex(row.abs().sort_values(ascending=False).index).head(10)",
        "metrics['xgb']",
    ],
    "07_model_validation_and_cutoff.ipynb": [
        "# 07 – Model Validation, Stability and Cut-off Strategy",
        SETUP,
        "from src import model_evaluation as me\n"
        "lv = pd.read_parquet(MODELS / 'pred_valid_lr.parquet'); xv = pd.read_parquet(MODELS / 'pred_valid_xgb.parquet')\n"
        "pd.DataFrame([me.evaluate(lv.TARGET, lv.lr_pd, name='Scorecard'), me.evaluate(xv.TARGET, xv.xgb_pd, name='XGBoost')])",
        "table('validation_metrics')",
        "fig('07_roc_curve', 450); fig('07_ks_curve_logistic', 550); fig('07_precision_recall', 450)",
        "fig('07_calibration', 450); fig('07_confusion_matrix', 800); fig('07_lift_gains')",
        "MD: ## Population stability",
        "table('psi_model_outputs')",
        "table('psi_variables').sort_values('psi_raw', ascending=False).head(15)",
        "fig('09_psi_variables_test', 700); fig('09_score_shift_test', 700)",
        "MD: ## Cut-off strategy",
        "table('cutoff_threshold_table')[['pd_cutoff','score_cutoff','approval_rate','approved_bad_rate','bad_rejection_rate','false_rejection_rate','proxy_value_R5_per_10k']]",
        "table('cutoff_strategies')[['strategy','pd_cutoff','score_cutoff','approval_rate','approved_bad_rate','bad_rejection_rate']]",
        "fig('10_cutoff_tradeoff', 700)",
        "MD: ## Decision framework (LOW → APPROVE, MEDIUM → MANUAL REVIEW, HIGH → REJECT)",
        "print(metrics['cutoff']['approve_below_pd'], metrics['cutoff']['reject_above_pd'])\n"
        "table('decision_framework_valid')",
        "MD: ## Model comparison",
        "table('model_comparison')",
    ],
}

if __name__ == "__main__":
    for name, cells in NOTEBOOKS.items():
        nbf.write(nb(cells), HERE / name)
        print("wrote", name)
