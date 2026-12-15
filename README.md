# Credit Risk Scorecard – Application Default Prediction

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-green.svg)](tests/)
[![Data: Kaggle Home Credit](https://img.shields.io/badge/data-Kaggle%20Home%20Credit-20BEFF.svg)](https://www.kaggle.com/competitions/home-credit-default-risk/data)

An end-to-end, industry-style application scorecard built on the Kaggle
**Home Credit Default Risk** data: data-quality assessment → credit-risk EDA → customer-level
feature engineering from 7 history tables → monotonic WoE binning and IV → statistically driven
feature selection → logistic-regression scorecard with points scaling → XGBoost challenger with
SHAP → validation (AUC, Gini, KS, calibration, lift) → PSI → approval cut-off strategy.

Every number in `reports/` is produced by the code in this repository at run time.

## Contents

- [Results](#results-validation-hold-out-92254-applicants-807-bad-rate)
- [Visual highlights](#visual-highlights)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Running](#running)
- [Reports](#reports)
- [Key methodological choices](#key-methodological-choices)
- [Limitations](#limitations)
- [License](#license)

## Results (validation hold-out: 92,254 applicants, 8.07% bad rate)

| Metric | Logistic WoE scorecard (18 characteristics) | XGBoost challenger (244 variables used) |
|---|---|---|
| ROC-AUC | 0.7575 (5-fold CV 0.7554 ± 0.0060) | 0.7938 (OOF 0.7908) |
| Gini | 0.515 | 0.588 |
| KS | 0.389 | 0.450 |
| Brier score | 0.0680 | 0.0654 |
| Mean PD vs observed | 8.07% vs 8.07% | 8.10% vs 8.07% |
| Score / PD PSI, train → Kaggle test | 0.004 | 0.015 |

* Scorecard: all coefficients have the expected sign and are significant (max p ≈ 3e-17); max VIF 1.72.
  Points (600 at 50:1, PDO 20) reproduce the model log-odds to 1e-14. Score bands A–G show
  default rates rising monotonically from 1.5% to 46%.
* **Recommended decision framework.** The Balanced strategy uses:
  * APPROVE when PD < 0.1055 (score ≥ 549): 75% of applicants, with a 4.4% bad rate among them.
  * MANUAL REVIEW for PDs in between.
  * REJECT when PD ≥ 0.1667 (score < 534): 12% of applicants, with a 24.9% bad rate among them.
  
  The reject threshold is the break-even PD under an assumed 5:1 loss-to-margin ratio. That ratio is a stated assumption and the report tests other values.
* **Recommendation.** Deploy the scorecard and keep XGBoost as a challenger. XGBoost adds 0.073 Gini, but the scorecard is
  transparent, monotonic, gives statistical inference and is simple to govern and deploy.
* **Watch item.** The scorecard characteristic `CREDIT_TERM_MONTHS` shifts strongly on the Kaggle test population
  (PSI 1.16), even though its effect on points is small.

Full pipeline runtime on a 10-core laptop is about 25 minutes, of which XGBoost tuning takes about 22.

## Visual highlights

| ROC curve | Score distribution |
|---|---|
| ![ROC curve](reports/figures/07_roc_curve.png) | ![Score distribution](reports/figures/05_score_distribution.png) |
| **Risk bands A–G** | **Cut-off trade-off** |
| ![Risk bands](reports/figures/05_risk_bands.png) | ![Cut-off trade-off](reports/figures/10_cutoff_tradeoff.png) |
| **Information Value ranking** | **XGBoost SHAP summary** |
| ![IV ranking](reports/figures/04_iv_ranking.png) | ![SHAP summary](reports/figures/06_xgb_shap_summary.png) |

All charts are in [`reports/figures/`](reports/figures/).

## Project structure

```
Credit_risk_score_card/
├── Dataset/                      raw Kaggle CSVs (unchanged)
├── data/
│   ├── raw -> ../Dataset         symlink; raw files are never modified
│   ├── processed/                Parquet caches of raw tables + train/valid/test splits
│   └── features/                 features_all.parquet (one row per SK_ID_CURR)
├── notebooks/                    01 … 07 phase notebooks (executed) + build_notebooks.py
├── src/
│   ├── config.py                 paths, seeds, conventions, all business assumptions
│   ├── data_loader.py            dtype-optimised loading + Parquet caching
│   ├── data_validation.py        profiling, key/relationship checks, outliers, leakage screen
│   ├── preprocessing.py          cleaning rules (shared by train & test), stratified split
│   ├── feature_engineering.py    aggregation of all history tables to applicant level
│   ├── woe_binning.py            WoE/IV framework (monotonic, quantile, equal-width, tree)
│   ├── feature_selection.py      IV, correlation, VIF, stepwise significance & sign checks
│   ├── scorecard.py              statsmodels logit, points scaling, verification, risk bands
│   ├── model_training.py         CV of the scorecard pipeline, XGBoost search / OOF / SHAP
│   ├── model_evaluation.py       AUC, Gini, KS, Brier, log loss, calibration, gains, HL test
│   ├── stability.py              PSI (numeric, categorical, binned)
│   ├── cutoff_strategy.py        threshold tables, strategies, proxy value, decision bands
│   ├── visualization.py          all charts
│   └── reporting.py              metric store + Markdown helpers
├── models/                       binner, scorecard, statsmodels result, XGBoost model, predictions, metrics.json
├── reports/                      Markdown reports, figures/, tables/ (CSV)
├── tests/                        pytest unit tests (WoE, scorecard maths, metrics, PSI, aggregations)
├── main.py                       pipeline CLI
├── requirements.txt
├── LICENSE
└── README.md
```

> **Not in the repository:** the raw Kaggle CSVs (`Dataset/`, about 2.5 GB, licensed by Kaggle), the Parquet
> caches in `data/`, and the large model files and predictions in `models/` (`*.pkl`, `*.parquet`,
> `xgb_model.json`, submission CSVs). Run the pipeline to recreate them. `models/metrics.json` and
> `models/selected_features.json` are committed.

## Setup

Python 3.12 is recommended (all dependencies have wheels for it).

```bash
# 1. environment
python3.12 -m venv .venv && source .venv/bin/activate     # or: uv venv .venv --python 3.12
pip install -r requirements.txt
# macOS: XGBoost needs OpenMP ->  brew install libomp

# 2. data – from https://www.kaggle.com/competitions/home-credit-default-risk/data
#    (accept the competition rules first)
kaggle competitions download -c home-credit-default-risk
unzip home-credit-default-risk.zip -d Dataset
ln -sfn ../Dataset data/raw          # data/raw must contain the 9 CSV files
```

Required files: `application_train.csv`, `application_test.csv`, `bureau.csv`, `bureau_balance.csv`,
`previous_application.csv`, `POS_CASH_balance.csv`, `installments_payments.csv`,
`credit_card_balance.csv`, `HomeCredit_columns_description.csv`.

## Running

```bash
python main.py                          # full pipeline (≈ see timings below)
python main.py --stages woe selection   # selected stages (they read earlier artefacts from disk)
python main.py --from-stage scorecard   # a stage and everything after it
python main.py --xgb-iter 4             # quicker XGBoost search
python main.py --rebuild                # ignore Parquet caches

python -m pytest -q tests               # unit tests

python notebooks/build_notebooks.py     # (re)generate notebooks
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

Stage order: `data_quality → features → eda → woe → selection → scorecard → xgboost → validation → psi → cutoff → comparison`.

## Reports

| # | Deliverable | File |
|---|---|---|
| 3 | Data quality report | `reports/data_quality_report.md` |
| 4 | EDA report | `reports/eda_report.md` |
| 5 | Feature engineering documentation | `reports/feature_engineering.md` (+ `tables/feature_catalogue.csv`) |
| 6 | WoE & IV ranking | `reports/woe_iv_report.md` (+ `tables/iv_ranking.csv`, `tables/woe_binning_tables.csv`) |
| 7 | Final feature list & selection report | `models/selected_features.json`, `reports/feature_selection_report.md` |
| 8 | Logistic regression summary | `reports/logistic_regression_summary.md`, `reports/logistic_regression_statsmodels_summary.txt` |
| 9 | Points-based scorecard | `reports/scorecard.md`, `tables/scorecard_points.csv` |
| 10 | XGBoost benchmark | `reports/xgboost_benchmark.md`, `models/xgb_model.json` |
| 11 | Model validation report | `reports/model_validation_report.md` |
| 12 | PSI analysis | `reports/psi_report.md` |
| 13 | Cut-off strategy | `reports/cutoff_strategy_report.md` |
| 14 | Model comparison | `reports/model_comparison_report.md` |
| 15 | Executive summary | `reports/executive_summary.md` |

## Key methodological choices

* **Leakage control** – only pre-application information; WoE bins, feature selection, hyper-parameters and
  classification thresholds are learned on the training split (thresholds on out-of-fold predictions); the 30%
  validation split is used once, for final evaluation. Scorecard CV re-fits the binning inside every fold.
* **WoE convention** – Good = 0, Bad = 1, WoE = ln(%Good/%Bad) with 0.5 smoothing; missing values get their own bin.
* **Monotonic binning** – quantile fine classing → pool-adjacent-violators merging → ≥5% population per bin, ≤8 bins.
* **Fair lending** – gender and marital status are analysed in EDA but excluded from both models.
* **Scaling** – 600 points at 50:1 good:bad odds, PDO 20; higher score = lower risk.
* **No invented economics** – cut-offs use a transparent proxy (goods approved − R × bads approved) with the
  loss/margin ratio R as an explicit, sensitivity-tested assumption.
* **Honest validation scope** – the data have no application dates, so validation is out-of-sample, not
  out-of-time; the Kaggle test set is unlabeled and used only for PSI.

## Limitations

TARGET is Home Credit's early-delinquency flag (not a Basel 90-DPD default); labels exist only for previously
approved applicants (no reject inference); no monetary data for profit-based cut-offs; no out-of-time sample.

## Tests

```bash
python -m pytest -q tests
```

The tests cover WoE/IV calculation and monotonic binning, scorecard points scaling, the evaluation metrics
(AUC, Gini, KS), PSI, and the history-table aggregations.

## Data and acknowledgements

The data come from the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
Kaggle competition. They are subject to the competition rules and are not redistributed here. Download them
yourself as described in [Setup](#setup).

## License

The code in this repository is released under the [MIT License](LICENSE). The license does not cover the
Kaggle dataset.
