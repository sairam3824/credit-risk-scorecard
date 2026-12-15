# MASTER PROJECT PROMPT: End-to-End Credit Risk Scorecard – Application Default Prediction

## 1. Role and Objective

Act as a Senior Credit Risk Modelling Specialist, Quantitative Risk Analyst, Machine Learning Engineer, and Python Developer with practical experience in retail lending, Basel credit risk concepts, Probability of Default (PD) modelling, application scorecards, and model validation.

I want to build a complete, industry-standard credit risk modelling project using the Kaggle Home Credit Default Risk dataset.

**Project Title:** Credit Risk Scorecard – Application Default Prediction

**Primary Objective:**
Develop an end-to-end application credit scoring system that predicts the probability of a loan applicant experiencing payment difficulties. Translate the predicted risk into an interpretable credit scorecard that a financial institution could use to support loan approval and rejection decisions.

This must be a realistic banking analytics project, not a basic classification exercise.

## 2. Dataset

Source:
https://www.kaggle.com/competitions/home-credit-default-risk/data

Use the following files wherever relevant:

1. application_train.csv
2. application_test.csv
3. bureau.csv
4. bureau_balance.csv
5. previous_application.csv
6. POS_CASH_balance.csv
7. installments_payments.csv
8. credit_card_balance.csv
9. HomeCredit_columns_description.csv

The primary target variable is TARGET:
- 0 = Applicant repaid the loan.
- 1 = Applicant experienced payment difficulties.

The application table is the primary customer-level table.

Understand the relationships between the datasets:

- SK_ID_CURR: Main application/customer identifier.
- SK_ID_BUREAU: Credit bureau loan identifier.
- SK_ID_PREV: Previous Home Credit loan identifier.

Before engineering features, inspect the data dictionary and understand the meaning of every relevant variable.

Never directly join one-to-many historical datasets without aggregating them to the application/customer level first.

## 3. Project Architecture

Build a modular, maintainable Python project with the following structure:

credit-risk-scorecard/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_woe_iv_analysis.ipynb
│   ├── 05_logistic_regression_scorecard.ipynb
│   ├── 06_xgboost_benchmark.ipynb
│   └── 07_model_validation_and_cutoff.ipynb
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── woe_binning.py
│   ├── feature_selection.py
│   ├── scorecard.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── stability.py
│   ├── cutoff_strategy.py
│   └── visualization.py
│
├── models/
├── reports/
│   ├── figures/
│   └── model_validation_report.md
│
├── tests/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore

Implement the project incrementally. Every module must contain working code, meaningful documentation, and appropriate error handling.

## 4. Phase 1: Data Understanding and Quality Assessment

Load all relevant CSV files.

Perform:

- Dataset dimensions and memory analysis.
- Data type inspection.
- Missing-value percentage analysis.
- Duplicate record identification.
- Unique customer and loan identifier checks.
- Target distribution analysis.
- Class imbalance analysis.
- Outlier detection.
- Cross-table relationship validation.
- Data dictionary interpretation.

Create a data quality report.

Identify variables that should be excluded because they are identifiers, contain leakage, or have no meaningful predictive value.

Pay particular attention to the temporal meaning of the variables and ensure that only information available at the time of the current loan application is used.

## 5. Phase 2: Exploratory Data Analysis

Perform detailed EDA from a credit risk perspective.

Analyze:

- Default rate across applicant demographics.
- Income and employment characteristics.
- Credit amount and annuity distributions.
- Loan-to-income ratios.
- Age and employment duration.
- External credit scores.
- Occupation and organization types.
- Housing and family characteristics.
- Previous loan repayment behaviour.
- Credit bureau exposure.
- Previous loan rejection and approval history.

Generate meaningful visualizations:

- Default distribution.
- Correlation heatmap.
- Missing-value heatmap.
- Default rate by categorical variables.
- Numeric feature distributions by TARGET.
- Risk segmentation plots.
- Credit and income distribution plots.

Explain the business implications of significant findings.

## 6. Phase 3: Feature Engineering

Build customer-level features by aggregating the historical datasets.

A. Application features:
- CREDIT_INCOME_RATIO
- ANNUITY_INCOME_RATIO
- GOODS_CREDIT_RATIO
- EMPLOYMENT_AGE_RATIO
- AGE_YEARS
- EMPLOYMENT_YEARS
- External source score combinations.
- Family and income-related features.

B. Bureau features:
- Total previous credit accounts.
- Active and closed credit accounts.
- Total credit exposure.
- Total outstanding debt.
- Overdue credit amount.
- Maximum overdue duration.
- Average credit utilization.
- Number of delinquent accounts.

C. Previous application features:
- Total previous applications.
- Approved and rejected applications.
- Previous approval ratio.
- Average requested credit.
- Average approved credit.
- Previous loan amount differences.
- Previous application behaviour.

D. Installment payment features:
- Total installments.
- Number of late payments.
- Average payment delay.
- Maximum payment delay.
- Payment-to-installment ratio.
- Underpayment frequency.
- Recent repayment behaviour.

E. Credit card features:
- Average balance.
- Maximum balance.
- Credit utilization.
- Payment ratios.
- Drawing amounts.
- Balance trends.

F. POS_CASH features:
- Active and completed accounts.
- Contract status.
- Remaining installments.
- Late payment indicators.

G. Bureau balance features:
- Monthly delinquency indicators.
- Number of overdue months.
- Worst historical credit status.
- Recent delinquency behaviour.

For historical tables, calculate aggregations such as:

- Mean
- Sum
- Minimum
- Maximum
- Standard deviation
- Count
- Ratios
- Recent-period statistics where meaningful.

Aggregate historical records by SK_ID_CURR before joining them to the application dataset.

Ensure the final feature table contains exactly one record per SK_ID_CURR.

Save the engineered features to Parquet files to reduce repeated processing time.

## 7. Phase 4: Weight of Evidence (WoE) and Information Value (IV)

This is one of the most important parts of the project.

Implement a proper credit-risk WoE binning framework.

For each selected feature:

1. Handle missing values explicitly.
2. Create appropriate numerical bins.
3. Group categorical variables into meaningful categories.
4. Ensure minimum bin population requirements.
5. Calculate good and bad applicant distributions.
6. Calculate WoE for each bin.
7. Calculate Information Value for each feature.
8. Generate binning and IV reports.

Use a consistent convention:

- Good = TARGET 0.
- Bad = TARGET 1.
- WoE = ln(% Good / % Bad).

Use smoothing to prevent division by zero.

Calculate:

IV = Σ (% Good - % Bad) × WoE

Generate an IV ranking report.

Use the following as indicative interpretation guidelines, not absolute rules:

- IV below 0.02: Weak predictive power.
- 0.02–0.10: Weak.
- 0.10–0.30: Medium.
- 0.30–0.50: Strong.
- Above 0.50: Investigate potential leakage or overfitting.

Compare numerical binning approaches and select an appropriate method for a scorecard.

Ensure WoE transformations are fitted only on training data and applied consistently to validation and test data.

Do not use TARGET information from validation data when learning bin boundaries.

Check whether WoE is reasonably monotonic with respect to default risk. Document exceptions.

## 8. Phase 5: Feature Selection

Perform feature selection using:

- Information Value.
- Correlation analysis.
- Multicollinearity analysis.
- Variance Inflation Factor (VIF).
- Business interpretability.
- Missing-value analysis.
- Statistical significance.

Remove redundant and highly correlated variables where justified.

Do not blindly remove variables based only on a fixed IV threshold.

Create a final feature selection report explaining why each variable was retained or excluded.

## 9. Phase 6: Logistic Regression Credit Scorecard

Develop an interpretable logistic regression model using WoE-transformed variables.

Requirements:

- Use statsmodels for statistical inference.
- Use scikit-learn where appropriate for pipelines and predictive evaluation.
- Examine coefficients and their signs.
- Calculate p-values, confidence intervals and odds ratios.
- Check multicollinearity.
- Examine model fit and residual diagnostics where appropriate.
- Investigate unexpected coefficient directions.
- Apply regularization if needed, documenting the rationale.

The model must estimate the probability of default.

Convert the logistic regression output into an actual points-based credit scorecard.

Implement score scaling using:

- Base score.
- Base odds.
- Points to Double the Odds (PDO).

Use a clearly documented scorecard convention in which higher scores represent lower default risk.

Calculate the points contributed by each variable and each WoE bin.

Create:
- Scorecard coefficient table.
- Points allocation table.
- Applicant-level score calculation.
- Risk band segmentation.
- Score distribution visualizations.

Verify that scorecard points reproduce the logistic regression log-odds and predicted probabilities, subject only to rounding.

## 10. Phase 7: XGBoost Benchmark Model

Build an XGBoost binary classification model as a challenger model.

Requirements:

- Handle class imbalance appropriately.
- Use stratified cross-validation.
- Perform reasonable hyperparameter tuning.
- Use early stopping where supported.
- Tune the classification threshold independently of model fitting.
- Generate feature importance.
- Calculate SHAP values for model explainability.

Compare XGBoost with the logistic regression scorecard.

The objective is not simply to maximize ROC-AUC. Explain the trade-off between predictive power, interpretability, stability and explainability.

## 11. Phase 8: Model Validation

Evaluate both models using a consistent validation methodology.

Use a stratified train/validation split and, where feasible, stratified cross-validation.

Calculate:

- ROC-AUC.
- Gini coefficient.
- Kolmogorov-Smirnov (KS) statistic.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Brier score.
- Log loss.
- Calibration curve.

Gini coefficient:

Gini = 2 × AUC - 1

Calculate KS using the maximum separation between cumulative good and bad distributions.

Generate:
- ROC curve.
- KS curve.
- Precision-recall curve.
- Calibration plot.
- Confusion matrix.
- Lift and gains charts.

Explain the business interpretation of every major metric.

Do not evaluate only on training performance.

## 12. Phase 9: Population Stability Index (PSI)

Implement PSI to assess population stability.

Calculate PSI for:

1. Individual important variables.
2. Model predicted probabilities.
3. Final credit scores.

Use consistent bins derived from a reference population.

Compare:
- Training population against validation population.
- Training population against the unlabeled Kaggle test population.

Interpret PSI using common indicative guidelines:

- PSI below 0.10: Generally stable.
- 0.10–0.25: Moderate shift.
- Above 0.25: Significant shift requiring investigation.

Explain that these are screening guidelines, not universal regulatory thresholds.

Clearly distinguish population distribution shift from actual model performance deterioration.

Do not claim temporal out-of-time validation unless genuine chronological data and a valid temporal split are available.

## 13. Phase 10: Credit Approval Cut-off Strategy

This is a critical business component.

Design a decision strategy based on predicted Probability of Default.

Evaluate multiple cut-off thresholds.

For each threshold, calculate:

- Approval rate.
- Rejection rate.
- Default rate among approved applicants.
- Good applicant approval rate.
- Bad applicant rejection rate.
- False approval rate.
- False rejection rate.
- Expected number of approved applications.

Create a threshold comparison table.

Model the trade-off between:

- Business growth.
- Credit risk.
- Approval volume.
- Portfolio quality.

Evaluate multiple approval strategies, such as:

- Conservative.
- Balanced.
- Growth-oriented.

Select the recommended cut-off based on explicitly stated business assumptions.

Do not assume a threshold of 0.5 is automatically appropriate for lending decisions.

If financial loss, interest income, recovery and acquisition cost data are unavailable, do not invent monetary profitability. Use transparent proxy metrics and clearly state the assumptions.

Create a decision framework:

LOW RISK → APPROVE
MEDIUM RISK → MANUAL REVIEW
HIGH RISK → REJECT

Define the risk bands using validation evidence.

## 14. Phase 11: Final Comparison and Business Recommendations

Create a comprehensive comparison of logistic regression and XGBoost.

Include:

- Predictive performance.
- Interpretability.
- Statistical significance.
- Feature importance.
- Stability.
- Calibration.
- Operational complexity.
- Credit risk business suitability.

Recommend the appropriate model for a traditional application scorecard and justify the decision.

Explain why a slightly lower-performing but more interpretable scorecard may be preferable in a regulated lending environment.

## 15. Phase 12: Final Deliverables

Produce the following:

1. Fully working Python source code.
2. Seven Jupyter notebooks.
3. Data quality report.
4. EDA report.
5. Feature engineering documentation.
6. WoE and IV ranking report.
7. Final selected feature list.
8. Logistic regression model summary.
9. Points-based scorecard.
10. XGBoost benchmark model.
11. Model validation report.
12. PSI analysis report.
13. Cut-off strategy report.
14. Model comparison report.
15. Final executive summary.
16. README with complete execution instructions.
17. requirements.txt.
18. Saved model artifacts.
19. Unit tests for important transformations and score calculations.

Create professional charts and tables suitable for a credit risk analytics presentation or interview.

## 16. Engineering Standards

- Use Python, Pandas, NumPy, Scikit-learn, statsmodels, XGBoost, Matplotlib and Seaborn.
- Use modular and reusable code.
- Set reproducible random seeds.
- Avoid unnecessary memory consumption.
- Use efficient data types and Parquet caching.
- Handle missing values and outliers carefully.
- Add logging and exception handling.
- Validate joins and customer-level uniqueness.
- Avoid target leakage.
- Ensure identical preprocessing between training and inference.
- Include unit tests.
- Keep raw datasets unchanged.
- Never fabricate model performance metrics or results.
- Never claim that an experiment has been completed unless the code has actually executed.

## 17. Execution Instructions

Work phase by phase.

First inspect the existing working directory and available dataset files.

If the dataset is missing, explain which files are required and how to download them from Kaggle.

Then:

1. Create the project structure.
2. Implement data loading and validation.
3. Execute the data quality analysis.
4. Proceed through feature engineering.
5. Build WoE and IV transformations.
6. Train and validate both models.
7. Construct the scorecard.
8. Develop the credit cut-off strategy.
9. Generate all reports.
10. Run the complete pipeline and tests.

After completing each phase:
- Explain what was implemented.
- Show important results.
- Identify errors or limitations.
- Confirm which outputs were successfully generated.

Do not stop after creating empty files or skeleton code.

Prioritize a statistically sound, interpretable and reproducible credit risk scorecard over unnecessary model complexity.

**Final objective:** Deliver a complete, interview-ready and technically defensible credit risk modelling project that demonstrates practical knowledge of retail lending, application scorecards, WoE/IV, logistic regression, XGBoost, model validation, population stability and credit approval decisioning.