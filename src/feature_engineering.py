"""Customer-level feature engineering.

Every historical (one-to-many) table is aggregated to exactly one row per SK_ID_CURR
*before* it is joined to the application table. No feature uses TARGET, so features
are built once for the union of train and test applicants and the same code serves
training and inference.

Temporal meaning: every DAYS_*/MONTHS_* column in the source data is relative to the
current application date (negative = before application). Only past behaviour is
summarised; planned/scheduled future dates (e.g. DAYS_CREDIT_ENDDATE > 0) are contract
terms known at application time.
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from . import config
from .data_loader import load_table
from .preprocessing import clean_application

log = config.get_logger(__name__)
ID = config.ID_COL
EPS = 1e-6


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def safe_div(a, b):
    """Element-wise a / b returning NaN where b is 0 or missing."""
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((b == 0) | np.isnan(b), np.nan, a / b)
    return out


def aggregate(df: pd.DataFrame, by: str, spec: dict[str, list[str]], prefix: str) -> pd.DataFrame:
    """Group-by aggregation with flattened, prefixed column names (PREFIX_COL_STAT)."""
    agg = df.groupby(by, observed=True).agg(spec)
    agg.columns = [f"{prefix}_{c}_{s}".upper() for c, s in agg.columns]
    return agg.astype("float32")


def _assert_unique(df: pd.DataFrame, name: str) -> None:
    if not df.index.is_unique:
        raise ValueError(f"{name}: aggregated table is not unique on {df.index.name}")


# --------------------------------------------------------------------------------------
# A. application features
# --------------------------------------------------------------------------------------
def application_features(app: pd.DataFrame) -> pd.DataFrame:
    """Ratios and transformations of the current application (known at application time)."""
    df = clean_application(app)
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["EMPLOYMENT_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25
    df["EMPLOYMENT_AGE_RATIO"] = safe_div(df["EMPLOYMENT_YEARS"], df["AGE_YEARS"])
    df["CREDIT_INCOME_RATIO"] = safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["GOODS_CREDIT_RATIO"] = safe_div(df["AMT_GOODS_PRICE"], df["AMT_CREDIT"])
    df["CREDIT_TERM_MONTHS"] = safe_div(df["AMT_CREDIT"], df["AMT_ANNUITY"])  # ≈ tenor in months
    df["CREDIT_GOODS_DIFF"] = df["AMT_CREDIT"] - df["AMT_GOODS_PRICE"]
    df["INCOME_PER_PERSON"] = safe_div(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    df["CHILDREN_RATIO"] = safe_div(df["CNT_CHILDREN"], df["CNT_FAM_MEMBERS"])
    df["REGISTRATION_YEARS"] = -df["DAYS_REGISTRATION"] / 365.25
    df["ID_PUBLISH_YEARS"] = -df["DAYS_ID_PUBLISH"] / 365.25
    df["PHONE_CHANGE_YEARS"] = -df["DAYS_LAST_PHONE_CHANGE"] / 365.25

    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].astype("float64")
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_MAX"] = ext.max(axis=1)
    df["EXT_SOURCE_STD"] = ext.std(axis=1)
    df["EXT_SOURCE_PROD"] = ext.prod(axis=1, min_count=3)
    df["EXT_SOURCE_NAN_COUNT"] = ext.isna().sum(axis=1)

    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOCUMENT_COUNT"] = df[doc_cols].sum(axis=1)
    req_cols = [c for c in df.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    df["BUREAU_ENQUIRIES_TOTAL"] = df[req_cols].sum(axis=1, min_count=1)
    contact = ["FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL"]
    df["CONTACT_FLAGS_COUNT"] = df[contact].sum(axis=1)
    df["REGION_MISMATCH_COUNT"] = df[[c for c in df.columns if c.startswith(("REG_", "LIVE_"))
                                      and c.endswith(("_REGION", "_CITY"))]].sum(axis=1)
    # Individual document flags are near-constant: keep the count, drop the 20 flags.
    df = df.drop(columns=doc_cols)
    return df


# --------------------------------------------------------------------------------------
# B + G. bureau and bureau_balance
# --------------------------------------------------------------------------------------
def bureau_balance_features(bb: pd.DataFrame) -> pd.DataFrame:
    """Monthly bureau status -> one row per SK_ID_BUREAU.

    STATUS: 'C' closed, 'X' unknown, '0' no DPD, '1' DPD 1-30, ..., '5' DPD 120+ / written off.
    """
    status = bb["STATUS"].astype(str)
    dpd = pd.to_numeric(status.where(~status.isin(["C", "X"])), errors="coerce").astype("float32")
    tmp = pd.DataFrame({
        "SK_ID_BUREAU": bb["SK_ID_BUREAU"].to_numpy(),
        "MONTHS_BALANCE": bb["MONTHS_BALANCE"].to_numpy(),
        "DPD_STATUS": dpd,
        "IS_DPD": (dpd >= 1).astype("float32"),
        "IS_DPD_RECENT12": ((dpd >= 1) & (bb["MONTHS_BALANCE"] >= -12)).astype("float32"),
        "IS_UNKNOWN": (status == "X").astype("float32"),
    })
    agg = tmp.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS=("MONTHS_BALANCE", "size"),
        BB_WORST_STATUS=("DPD_STATUS", "max"),
        BB_DPD_MONTHS=("IS_DPD", "sum"),
        BB_DPD_MONTHS_RECENT12=("IS_DPD_RECENT12", "sum"),
        BB_UNKNOWN_SHARE=("IS_UNKNOWN", "mean"),
    )
    agg["BB_DPD_SHARE"] = agg["BB_DPD_MONTHS"] / agg["BB_MONTHS"]
    return agg.astype("float32")


def bureau_features(bureau: pd.DataFrame, bb: pd.DataFrame) -> pd.DataFrame:
    """External credit bureau history -> one row per SK_ID_CURR."""
    b = bureau.copy()
    bbf = bureau_balance_features(bb)
    b = b.merge(bbf, left_on="SK_ID_BUREAU", right_index=True, how="left")
    active = b["CREDIT_ACTIVE"].astype(str)
    ctype = b["CREDIT_TYPE"].astype(str)
    b["IS_ACTIVE"] = (active == "Active").astype("float32")
    b["IS_CLOSED"] = (active == "Closed").astype("float32")
    b["IS_BAD_DEBT"] = (active == "Bad debt").astype("float32")
    b["IS_CREDIT_CARD"] = (ctype == "Credit card").astype("float32")
    b["IS_MICROLOAN"] = (ctype == "Microloan").astype("float32")
    b["IS_MORTGAGE_CAR"] = ctype.isin(["Mortgage", "Car loan"]).astype("float32")
    b["IS_DELINQUENT"] = ((b["CREDIT_DAY_OVERDUE"] > 0) | (b["AMT_CREDIT_MAX_OVERDUE"] > 0)
                          | (b["BB_WORST_STATUS"] >= 1)).astype("float32")
    b["IS_RECENT_12M"] = (b["DAYS_CREDIT"] >= -365).astype("float32")
    b["DEBT_CREDIT_RATIO"] = safe_div(b["AMT_CREDIT_SUM_DEBT"], b["AMT_CREDIT_SUM"])
    b["DEBT_CREDIT_RATIO"] = np.clip(b["DEBT_CREDIT_RATIO"], -1, 5)
    for col in ("AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE", "AMT_ANNUITY"):
        b[f"ACTIVE_{col}"] = b[col].where(b["IS_ACTIVE"] == 1)
    b["ACTIVE_DEBT_CREDIT_RATIO"] = b["DEBT_CREDIT_RATIO"].where(b["IS_ACTIVE"] == 1)

    spec = {
        "SK_ID_BUREAU": ["count"],
        "IS_ACTIVE": ["sum", "mean"],
        "IS_CLOSED": ["sum"],
        "IS_BAD_DEBT": ["sum"],
        "IS_CREDIT_CARD": ["sum"],
        "IS_MICROLOAN": ["sum"],
        "IS_MORTGAGE_CAR": ["sum"],
        "IS_DELINQUENT": ["sum", "mean"],
        "IS_RECENT_12M": ["sum"],
        "DAYS_CREDIT": ["min", "max", "mean"],
        "DAYS_CREDIT_ENDDATE": ["max", "mean"],
        "DAYS_CREDIT_UPDATE": ["mean"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"],
        "AMT_CREDIT_MAX_OVERDUE": ["max", "mean"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "AMT_CREDIT_SUM": ["sum", "mean", "max"],
        "AMT_CREDIT_SUM_DEBT": ["sum", "mean"],
        "AMT_CREDIT_SUM_OVERDUE": ["sum", "max"],
        "AMT_CREDIT_SUM_LIMIT": ["sum"],
        "ACTIVE_AMT_CREDIT_SUM": ["sum"],
        "ACTIVE_AMT_CREDIT_SUM_DEBT": ["sum"],
        "ACTIVE_AMT_ANNUITY": ["sum"],
        "DEBT_CREDIT_RATIO": ["mean", "max"],
        "ACTIVE_DEBT_CREDIT_RATIO": ["mean"],
        "BB_WORST_STATUS": ["max", "mean"],
        "BB_DPD_MONTHS": ["sum"],
        "BB_DPD_MONTHS_RECENT12": ["sum"],
        "BB_DPD_SHARE": ["mean", "max"],
        "BB_MONTHS": ["mean", "sum"],
        "BB_UNKNOWN_SHARE": ["mean"],
    }
    out = aggregate(b, ID, spec, "BUREAU")
    out = out.rename(columns={"BUREAU_SK_ID_BUREAU_COUNT": "BUREAU_N_ACCOUNTS",
                              "BUREAU_IS_ACTIVE_SUM": "BUREAU_N_ACTIVE",
                              "BUREAU_IS_ACTIVE_MEAN": "BUREAU_ACTIVE_SHARE",
                              "BUREAU_IS_CLOSED_SUM": "BUREAU_N_CLOSED",
                              "BUREAU_IS_DELINQUENT_SUM": "BUREAU_N_DELINQUENT",
                              "BUREAU_IS_DELINQUENT_MEAN": "BUREAU_DELINQUENT_SHARE",
                              "BUREAU_BB_WORST_STATUS_MAX": "BUREAU_WORST_STATUS_EVER",
                              "BUREAU_IS_RECENT_12M_SUM": "BUREAU_N_OPENED_LAST_12M"})
    out["BUREAU_ACTIVE_UTILISATION"] = safe_div(out["BUREAU_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM"],
                                                out["BUREAU_ACTIVE_AMT_CREDIT_SUM_SUM"])
    _assert_unique(out, "bureau")
    return out


# --------------------------------------------------------------------------------------
# C. previous applications
# --------------------------------------------------------------------------------------
def previous_application_features(prev: pd.DataFrame) -> pd.DataFrame:
    p = prev.copy()
    for c in [c for c in p.columns if c.startswith("DAYS_")]:
        p.loc[p[c] == config.DAYS_ANOMALY, c] = np.nan
    status = p["NAME_CONTRACT_STATUS"].astype(str)
    p["IS_APPROVED"] = (status == "Approved").astype("float32")
    p["IS_REFUSED"] = (status == "Refused").astype("float32")
    p["IS_CANCELED"] = (status == "Canceled").astype("float32")
    p["IS_LAST_YEAR"] = (p["DAYS_DECISION"] >= -365).astype("float32")
    p["IS_REFUSED_LAST_YEAR"] = p["IS_REFUSED"] * p["IS_LAST_YEAR"]
    p["APP_CREDIT_DIFF"] = p["AMT_APPLICATION"] - p["AMT_CREDIT"]   # >0: granted less than asked
    p["APP_CREDIT_RATIO"] = safe_div(p["AMT_CREDIT"], p["AMT_APPLICATION"])
    p["IS_HIGH_YIELD"] = (p["NAME_YIELD_GROUP"].astype(str) == "high").astype("float32")
    p["IS_NEW_CLIENT"] = (p["NAME_CLIENT_TYPE"].astype(str) == "New").astype("float32")
    p["APPROVED_AMT_CREDIT"] = p["AMT_CREDIT"].where(p["IS_APPROVED"] == 1)
    p["REFUSED_AMT_APPLICATION"] = p["AMT_APPLICATION"].where(p["IS_REFUSED"] == 1)
    # approved loans still running at the current application date (planned last due in future)
    p["IS_STILL_ACTIVE"] = ((p["IS_APPROVED"] == 1) & (p["DAYS_LAST_DUE_1ST_VERSION"] > 0)).astype("float32")

    spec = {
        "SK_ID_PREV": ["count"],
        "IS_APPROVED": ["sum", "mean"],
        "IS_REFUSED": ["sum", "mean"],
        "IS_CANCELED": ["sum"],
        "IS_LAST_YEAR": ["sum"],
        "IS_REFUSED_LAST_YEAR": ["sum"],
        "IS_HIGH_YIELD": ["mean"],
        "IS_STILL_ACTIVE": ["sum"],
        "AMT_APPLICATION": ["mean", "max"],
        "AMT_CREDIT": ["mean", "sum"],
        "APPROVED_AMT_CREDIT": ["mean", "max"],
        "REFUSED_AMT_APPLICATION": ["mean"],
        "AMT_ANNUITY": ["mean"],
        "APP_CREDIT_DIFF": ["mean", "max"],
        "APP_CREDIT_RATIO": ["mean", "min"],
        "AMT_DOWN_PAYMENT": ["mean"],
        "RATE_DOWN_PAYMENT": ["mean"],
        "CNT_PAYMENT": ["mean", "max"],
        "DAYS_DECISION": ["max", "min", "mean"],
        "DAYS_LAST_DUE_1ST_VERSION": ["max"],
    }
    out = aggregate(p, ID, spec, "PREV")
    out = out.rename(columns={"PREV_SK_ID_PREV_COUNT": "PREV_N_APPLICATIONS",
                              "PREV_IS_APPROVED_SUM": "PREV_N_APPROVED",
                              "PREV_IS_APPROVED_MEAN": "PREV_APPROVAL_RATIO",
                              "PREV_IS_REFUSED_SUM": "PREV_N_REFUSED",
                              "PREV_IS_REFUSED_MEAN": "PREV_REFUSAL_RATIO",
                              "PREV_IS_CANCELED_SUM": "PREV_N_CANCELED",
                              "PREV_IS_LAST_YEAR_SUM": "PREV_N_LAST_YEAR",
                              "PREV_IS_REFUSED_LAST_YEAR_SUM": "PREV_N_REFUSED_LAST_YEAR",
                              "PREV_IS_STILL_ACTIVE_SUM": "PREV_N_STILL_ACTIVE",
                              "PREV_DAYS_DECISION_MAX": "PREV_DAYS_SINCE_LAST_DECISION"})
    _assert_unique(out, "previous_application")
    return out


# --------------------------------------------------------------------------------------
# D. installment payments
# --------------------------------------------------------------------------------------
def installment_features(inst: pd.DataFrame) -> pd.DataFrame:
    """Repayment behaviour on previous Home Credit loans.

    Partial payments create several rows per instalment, so rows are first collapsed to
    one row per (SK_ID_PREV, version, instalment number): total paid and the date of the
    last payment. Days-past-due = DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT (>0 means late).
    """
    keys = ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]
    i = inst.groupby(keys, observed=True, sort=False).agg(
        DAYS_INSTALMENT=("DAYS_INSTALMENT", "first"),
        DAYS_ENTRY_PAYMENT=("DAYS_ENTRY_PAYMENT", "max"),
        AMT_INSTALMENT=("AMT_INSTALMENT", "first"),
        AMT_PAYMENT=("AMT_PAYMENT", "sum"),
    ).reset_index()
    i["DPD"] = (i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]).clip(lower=0)
    i["DBD"] = (i["DAYS_INSTALMENT"] - i["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    i["IS_LATE"] = (i["DPD"] > 0).astype("float32")
    i["IS_LATE_30"] = (i["DPD"] > 30).astype("float32")
    i["PAYMENT_RATIO"] = np.clip(safe_div(i["AMT_PAYMENT"], i["AMT_INSTALMENT"]), 0, 5)
    i["IS_UNDERPAID"] = (i["AMT_PAYMENT"] < i["AMT_INSTALMENT"] - 1).astype("float32")
    i["UNDERPAID_AMT"] = (i["AMT_INSTALMENT"] - i["AMT_PAYMENT"]).clip(lower=0)
    recent = i["DAYS_INSTALMENT"] >= -365
    i["RECENT_IS_LATE"] = i["IS_LATE"].where(recent)
    i["RECENT_DPD"] = i["DPD"].where(recent)
    i["RECENT_PAYMENT_RATIO"] = i["PAYMENT_RATIO"].where(recent)

    spec = {
        "SK_ID_PREV": ["nunique"],
        "NUM_INSTALMENT_NUMBER": ["count"],
        "IS_LATE": ["sum", "mean"],
        "IS_LATE_30": ["sum"],
        "DPD": ["mean", "max", "std"],
        "DBD": ["mean"],
        "PAYMENT_RATIO": ["mean", "min"],
        "IS_UNDERPAID": ["sum", "mean"],
        "UNDERPAID_AMT": ["sum"],
        "AMT_PAYMENT": ["sum"],
        "AMT_INSTALMENT": ["mean"],
        "RECENT_IS_LATE": ["mean"],
        "RECENT_DPD": ["mean", "max"],
        "RECENT_PAYMENT_RATIO": ["mean"],
        "DAYS_INSTALMENT": ["max"],
    }
    out = aggregate(i, ID, spec, "INST")
    out = out.rename(columns={"INST_SK_ID_PREV_NUNIQUE": "INST_N_LOANS",
                              "INST_NUM_INSTALMENT_NUMBER_COUNT": "INST_N_INSTALMENTS",
                              "INST_IS_LATE_SUM": "INST_N_LATE",
                              "INST_IS_LATE_MEAN": "INST_LATE_SHARE",
                              "INST_IS_LATE_30_SUM": "INST_N_LATE_30",
                              "INST_IS_UNDERPAID_SUM": "INST_N_UNDERPAID",
                              "INST_IS_UNDERPAID_MEAN": "INST_UNDERPAID_SHARE",
                              "INST_RECENT_IS_LATE_MEAN": "INST_RECENT12M_LATE_SHARE",
                              "INST_RECENT_DPD_MEAN": "INST_RECENT12M_DPD_MEAN",
                              "INST_RECENT_DPD_MAX": "INST_RECENT12M_DPD_MAX",
                              "INST_RECENT_PAYMENT_RATIO_MEAN": "INST_RECENT12M_PAYMENT_RATIO_MEAN"})
    _assert_unique(out, "installments")
    return out


# --------------------------------------------------------------------------------------
# E. credit card balance
# --------------------------------------------------------------------------------------
def credit_card_features(cc: pd.DataFrame) -> pd.DataFrame:
    c = cc.copy()
    c["UTILISATION"] = np.clip(safe_div(c["AMT_BALANCE"], c["AMT_CREDIT_LIMIT_ACTUAL"]), -1, 5)
    c["PAYMENT_MIN_RATIO"] = np.clip(safe_div(c["AMT_PAYMENT_TOTAL_CURRENT"],
                                              c["AMT_INST_MIN_REGULARITY"]), 0, 20)
    c["IS_BELOW_MIN_PAYMENT"] = ((c["AMT_INST_MIN_REGULARITY"] > 0)
                                 & (c["AMT_PAYMENT_TOTAL_CURRENT"] < c["AMT_INST_MIN_REGULARITY"])
                                 ).astype("float32")
    c["IS_DPD"] = (c["SK_DPD_DEF"] > 0).astype("float32")
    recent = c["MONTHS_BALANCE"] >= -6
    c["RECENT_BALANCE"] = c["AMT_BALANCE"].where(recent)
    c["RECENT_UTILISATION"] = c["UTILISATION"].where(recent)
    spec = {
        "SK_ID_PREV": ["nunique"],
        "MONTHS_BALANCE": ["count"],
        "AMT_BALANCE": ["mean", "max"],
        "AMT_CREDIT_LIMIT_ACTUAL": ["mean", "max"],
        "UTILISATION": ["mean", "max"],
        "PAYMENT_MIN_RATIO": ["mean"],
        "IS_BELOW_MIN_PAYMENT": ["sum", "mean"],
        "AMT_DRAWINGS_CURRENT": ["mean", "max"],
        "AMT_DRAWINGS_ATM_CURRENT": ["mean"],
        "CNT_DRAWINGS_CURRENT": ["mean"],
        "AMT_PAYMENT_TOTAL_CURRENT": ["mean"],
        "SK_DPD_DEF": ["max"],
        "IS_DPD": ["sum"],
        "RECENT_BALANCE": ["mean"],
        "RECENT_UTILISATION": ["mean"],
    }
    out = aggregate(c, ID, spec, "CC")
    out = out.rename(columns={"CC_SK_ID_PREV_NUNIQUE": "CC_N_CARDS",
                              "CC_MONTHS_BALANCE_COUNT": "CC_N_MONTHS",
                              "CC_IS_DPD_SUM": "CC_N_DPD_MONTHS"})
    # balance trend: recent (6m) average balance relative to lifetime average (>1 = rising)
    out["CC_BALANCE_TREND"] = safe_div(out["CC_RECENT_BALANCE_MEAN"], out["CC_AMT_BALANCE_MEAN"])
    _assert_unique(out, "credit_card")
    return out


# --------------------------------------------------------------------------------------
# F. POS / cash balance
# --------------------------------------------------------------------------------------
def pos_cash_features(pos: pd.DataFrame) -> pd.DataFrame:
    p = pos.copy()
    p["IS_DPD"] = (p["SK_DPD_DEF"] > 0).astype("float32")
    p["IS_DPD_RECENT12"] = ((p["SK_DPD_DEF"] > 0) & (p["MONTHS_BALANCE"] >= -12)).astype("float32")
    # latest snapshot per previous contract -> status / remaining instalments
    last = (p.sort_values("MONTHS_BALANCE").groupby("SK_ID_PREV", observed=True).tail(1))
    st = last["NAME_CONTRACT_STATUS"].astype(str)
    last = last.assign(LAST_ACTIVE=(st == "Active").astype("float32"),
                       LAST_COMPLETED=(st == "Completed").astype("float32"))
    last_agg = last.groupby(ID).agg(
        POS_N_ACTIVE=("LAST_ACTIVE", "sum"),
        POS_N_COMPLETED=("LAST_COMPLETED", "sum"),
        POS_REMAINING_INSTALMENTS_SUM=("CNT_INSTALMENT_FUTURE", "sum"),
        POS_REMAINING_INSTALMENTS_MEAN=("CNT_INSTALMENT_FUTURE", "mean"),
    ).astype("float32")
    spec = {
        "SK_ID_PREV": ["nunique"],
        "MONTHS_BALANCE": ["count", "min"],
        "CNT_INSTALMENT": ["mean"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max"],
        "IS_DPD": ["sum", "mean"],
        "IS_DPD_RECENT12": ["sum"],
    }
    out = aggregate(p, ID, spec, "POS")
    out = out.rename(columns={"POS_SK_ID_PREV_NUNIQUE": "POS_N_CONTRACTS",
                              "POS_MONTHS_BALANCE_COUNT": "POS_N_MONTHS",
                              "POS_IS_DPD_SUM": "POS_N_LATE_MONTHS",
                              "POS_IS_DPD_MEAN": "POS_LATE_SHARE",
                              "POS_IS_DPD_RECENT12_SUM": "POS_N_LATE_MONTHS_RECENT12"})
    out = out.join(last_agg, how="left")
    out["POS_COMPLETED_SHARE"] = safe_div(out["POS_N_COMPLETED"], out["POS_N_CONTRACTS"])
    _assert_unique(out, "pos_cash")
    return out


# --------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------
def cross_table_features(df: pd.DataFrame) -> pd.DataFrame:
    """Affordability features combining the application with bureau exposure."""
    df = df.copy()  # de-fragment after the many joins
    df["BUREAU_DEBT_INCOME_RATIO"] = safe_div(df["BUREAU_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM"],
                                              df["AMT_INCOME_TOTAL"])
    total_annuity = df["AMT_ANNUITY"].astype("float64") + df["BUREAU_ACTIVE_AMT_ANNUITY_SUM"].fillna(0)
    df["TOTAL_ANNUITY_INCOME_RATIO"] = safe_div(total_annuity, df["AMT_INCOME_TOTAL"])
    df["HAS_BUREAU_HISTORY"] = df["BUREAU_N_ACCOUNTS"].notna().astype(np.int8)
    df["HAS_PREV_APPLICATION"] = df["PREV_N_APPLICATIONS"].notna().astype(np.int8)
    return df


def build_feature_table(use_cache: bool = True) -> pd.DataFrame:
    """Build the full customer-level feature table for train + test applicants.

    Output: data/features/features_all.parquet, one row per SK_ID_CURR, with TARGET
    (NaN for Kaggle test) and IS_TRAIN flag.
    """
    out_path = config.FEATURES_DIR / "features_all.parquet"
    if use_cache and out_path.exists():
        log.info("Loading cached feature table %s", out_path.name)
        return pd.read_parquet(out_path)

    train = load_table("application_train")
    test = load_table("application_test")
    train["IS_TRAIN"] = np.int8(1)
    test["IS_TRAIN"] = np.int8(0)
    app = pd.concat([train, test], ignore_index=True)
    for c in app.columns:  # categories differ between train and test -> unify
        if app[c].dtype == object or pd.api.types.is_string_dtype(app[c]):
            app[c] = app[c].astype("category")
    del train, test
    n_app = len(app)
    feats = application_features(app)
    del app
    gc.collect()
    log.info("Application features: %s", feats.shape)

    blocks = []
    log.info("Bureau + bureau_balance ...")
    bur = bureau_features(load_table("bureau"), load_table("bureau_balance"))
    blocks.append(bur)
    gc.collect()
    log.info("Previous applications ...")
    blocks.append(previous_application_features(load_table("previous_application")))
    gc.collect()
    log.info("Installments ...")
    blocks.append(installment_features(load_table("installments")))
    gc.collect()
    log.info("Credit card ...")
    blocks.append(credit_card_features(load_table("credit_card")))
    gc.collect()
    log.info("POS cash ...")
    blocks.append(pos_cash_features(load_table("pos_cash")))
    gc.collect()

    df = feats.set_index(ID)
    for blk in blocks:
        df = df.join(blk, how="left")
        if len(df) != n_app:
            raise ValueError(f"Join changed row count: {n_app} -> {len(df)}")
    df = cross_table_features(df).reset_index()
    if df[ID].duplicated().any():
        raise ValueError("Final feature table is not unique on SK_ID_CURR")
    # replace +/-inf produced by any ratio with NaN
    num = df.select_dtypes("number").columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    df.to_parquet(out_path, index=False)
    log.info("Feature table saved: %s rows x %s cols -> %s", f"{len(df):,}", df.shape[1], out_path)
    return df


def feature_catalogue(df: pd.DataFrame) -> pd.DataFrame:
    """Source table + missing share for every engineered column (documentation)."""
    prefixes = {"BUREAU_": "bureau + bureau_balance", "PREV_": "previous_application",
                "INST_": "installments_payments", "CC_": "credit_card_balance",
                "POS_": "POS_CASH_balance"}
    rows = []
    for c in df.columns:
        src = next((v for k, v in prefixes.items() if c.startswith(k)), "application")
        if c in ("BUREAU_DEBT_INCOME_RATIO", "TOTAL_ANNUITY_INCOME_RATIO",
                 "HAS_BUREAU_HISTORY", "HAS_PREV_APPLICATION"):
            src = "cross-table"
        rows.append({"feature": c, "source": src, "dtype": str(df[c].dtype),
                     "missing_pct": round(100 * df[c].isna().mean(), 2)})
    return pd.DataFrame(rows)
