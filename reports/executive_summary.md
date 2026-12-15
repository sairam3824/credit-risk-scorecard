# Executive Summary – Credit Risk Scorecard: Application Default Prediction

## Objective
Predict the probability that a Home Credit applicant will experience payment difficulties and turn it
into an interpretable points-based scorecard and an approve / review / reject decision framework.

## Data
* 307,511 labelled applications (8.07% with payment difficulties; 11.4 goods per bad)
  and 48,744 unlabeled Kaggle test applications.
* Seven history tables (bureau, bureau balance, previous applications, instalments, credit card, POS/cash)
  aggregated to one row per applicant → 264 columns. Only pre-application information is used.
* Stratified 70/30 train/validation split; validation untouched until final evaluation. No application dates exist,
  so validation is out-of-sample, not out-of-time.

## Model
* Monotonic WoE binning on training data; IV ranking; correlation, VIF, significance and sign filters →
  **18 characteristics** (max VIF 1.72).
* Logistic regression (statsmodels): all coefficients have the expected sign and p < 2.9e-17.
* Scaling: 600 points at 50:1 odds, 20 points to double the odds; points reproduce the model
  log-odds exactly (max rounding effect 4.5 points).

## Results (validation set, 92,254 applicants)
| Metric | Scorecard | XGBoost challenger |
|---|---|---|
| ROC-AUC | 0.7575 | 0.7938 |
| Gini | 0.5149 | 0.5876 |
| KS | 0.3894 | 0.4501 |
| Brier score | 0.0680 | 0.0654 |
| Mean PD (observed 8.07%) | 8.07% | 8.10% |

* Scorecard 5-fold CV AUC 0.7554 ± 0.0060 – stable; validation in line with CV.
* Score bands rank-order default monotonically; PDs are well calibrated across deciles.
* PSI: train→validation ≈ 0 (as expected); train→Kaggle test score PSI 0.004
  (stable) – a population-shift screen, not evidence of performance change.
* **Watch item:** scorecard characteristic `CREDIT_TERM_MONTHS` shifts strongly on the test population (PSI 1.16) although its points impact is small (-1.0 points on average); investigate the loan-term mix before deployment.

## Decision strategy (assumption-based, no monetary data)
| Decision | Rule | Validation share | Observed bad rate |
|---|---|---|---|
| APPROVE | PD < 0.1055 | 75.1% | 4.41% |
| MANUAL REVIEW | in between | 12.5% | 13.41% |
| REJECT | PD ≥ 0.1667 | 12.4% | 24.88% |

The Balanced strategy approves ≈75% of applicants automatically with a 4.41% bad rate in the
approved book versus 8.07% for the whole population. Reject threshold = break-even PD under an
assumed 5:1 loss-to-margin ratio; sensitivity to that ratio is reported.

## Recommendation
Deploy the **logistic WoE scorecard** as the application scorecard and retain **XGBoost as a challenger**. XGBoost
adds 0.073 Gini points, but the scorecard offers transparent points, reason codes, statistical inference,
monotonic behaviour and simple, auditable deployment – properties a regulated lender needs and a model-risk
function can validate.

## Key limitations and next steps
1. Obtain application dates for an out-of-time validation and vintage monitoring.
2. Add pricing / LGD / cost data to replace the proxy cut-off with expected-profit optimisation.
3. Reject inference (labels only exist for previously approved applicants).
4. Fairness testing of outcomes across protected groups (gender is excluded as an input but outcome
   parity should still be monitored).
5. Monthly PSI/characteristic monitoring and annual re-validation.

Detailed reports: `data_quality_report.md`, `eda_report.md`, `feature_engineering.md`, `woe_iv_report.md`,
`feature_selection_report.md`, `logistic_regression_summary.md`, `scorecard.md`, `xgboost_benchmark.md`,
`model_validation_report.md`, `psi_report.md`, `cutoff_strategy_report.md`, `model_comparison_report.md`.
