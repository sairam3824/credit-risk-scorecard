"""Tests for the customer-level aggregation logic."""
import numpy as np
import pandas as pd

from src.feature_engineering import (bureau_balance_features, bureau_features, installment_features,
                                     safe_div)
from src.preprocessing import clean_application


def test_safe_div():
    out = safe_div(np.array([1.0, 1.0, 1.0]), np.array([2.0, 0.0, np.nan]))
    assert out[0] == 0.5 and np.isnan(out[1]) and np.isnan(out[2])


def test_bureau_balance_status_mapping():
    bb = pd.DataFrame({"SK_ID_BUREAU": [1, 1, 1, 1, 2, 2],
                       "MONTHS_BALANCE": [0, -1, -2, -20, 0, -1],
                       "STATUS": ["C", "X", "2", "0", "0", "5"]})
    f = bureau_balance_features(bb)
    assert f.loc[1, "BB_WORST_STATUS"] == 2
    assert f.loc[1, "BB_DPD_MONTHS"] == 1
    assert f.loc[1, "BB_UNKNOWN_SHARE"] == 0.25
    assert f.loc[2, "BB_WORST_STATUS"] == 5 and f.loc[2, "BB_DPD_MONTHS_RECENT12"] == 1


def test_bureau_one_row_per_applicant():
    bureau = pd.DataFrame({
        "SK_ID_CURR": [10, 10, 11], "SK_ID_BUREAU": [1, 2, 3],
        "CREDIT_ACTIVE": ["Active", "Closed", "Active"], "CREDIT_TYPE": ["Consumer credit"] * 3,
        "CREDIT_DAY_OVERDUE": [0, 0, 5], "AMT_CREDIT_MAX_OVERDUE": [np.nan, 0, 100.0],
        "DAYS_CREDIT": [-100, -800, -50], "DAYS_CREDIT_ENDDATE": [200, -300, 100],
        "DAYS_CREDIT_UPDATE": [-1, -300, -2], "CNT_CREDIT_PROLONG": [0, 0, 1],
        "AMT_CREDIT_SUM": [1000.0, 500, 2000], "AMT_CREDIT_SUM_DEBT": [400.0, 0, 2000],
        "AMT_CREDIT_SUM_OVERDUE": [0.0, 0, 100], "AMT_CREDIT_SUM_LIMIT": [0.0, 0, 0],
        "AMT_ANNUITY": [50.0, np.nan, 100]})
    bb = pd.DataFrame({"SK_ID_BUREAU": [1, 3], "MONTHS_BALANCE": [0, 0], "STATUS": ["0", "1"]})
    f = bureau_features(bureau, bb)
    assert f.index.is_unique and set(f.index) == {10, 11}
    assert f.loc[10, "BUREAU_N_ACCOUNTS"] == 2 and f.loc[10, "BUREAU_N_ACTIVE"] == 1
    assert f.loc[11, "BUREAU_N_DELINQUENT"] == 1
    assert f.loc[10, "BUREAU_ACTIVE_UTILISATION"] == 0.4


def test_installments_partial_payments_collapsed():
    inst = pd.DataFrame({
        "SK_ID_PREV": [1, 1, 1], "SK_ID_CURR": [10, 10, 10],
        "NUM_INSTALMENT_VERSION": [1.0, 1.0, 1.0], "NUM_INSTALMENT_NUMBER": [1, 1, 2],
        "DAYS_INSTALMENT": [-60.0, -60.0, -30.0], "DAYS_ENTRY_PAYMENT": [-65.0, -55.0, -30.0],
        "AMT_INSTALMENT": [100.0, 100.0, 100.0], "AMT_PAYMENT": [60.0, 40.0, 80.0]})
    f = installment_features(inst)
    assert f.loc[10, "INST_N_INSTALMENTS"] == 2          # split payment counted once
    assert f.loc[10, "INST_N_LATE"] == 1                 # last part of instalment 1 paid 5 days late
    assert f.loc[10, "INST_DPD_MAX"] == 5
    assert f.loc[10, "INST_N_UNDERPAID"] == 1            # instalment 2 underpaid


def test_clean_application_sentinel():
    app = pd.DataFrame({"DAYS_EMPLOYED": [-100, 365243], "CODE_GENDER": ["F", "XNA"],
                        "ORGANIZATION_TYPE": ["XNA", "Bank"]})
    c = clean_application(app)
    assert c["DAYS_EMPLOYED_ANOM"].tolist() == [0, 1]
    assert np.isnan(c.loc[1, "DAYS_EMPLOYED"])
    assert c["CODE_GENDER"].isna().tolist() == [False, True]
    assert c["ORGANIZATION_TYPE"].isna().tolist() == [True, False]
