
"""
Invoice Risk Scoring Module

Purpose:
    Predict invoice late-payment probability and expected delay.

Risk bands:
    LOW:    probability < 0.30
    MEDIUM: 0.30 <= probability < 0.60
    HIGH:   probability >= 0.60

Important:
    - Classifier probability is the primary risk indicator.
    - Regressor predicts delay days after the due date.
    - Expected delay is reported separately, not added to risk probability.
    - Thresholds are operational choices, not independently optimized cutoffs.
"""

from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

MODEL_DIR = Path("models")

CLASSIFIER_PATH = (
    MODEL_DIR / "random_forest_calibrated_corrected.joblib"
)

REGRESSOR_PATH = (
    MODEL_DIR / "week5_gradient_boosting_capped_172_corrected.joblib"
)

DATA_PATH = Path("datasets/processed/invoices_features_all.parquet")


# --------------------------------------------------
# RISK THRESHOLDS
# --------------------------------------------------

LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.60


# --------------------------------------------------
# MODEL FEATURES
# --------------------------------------------------

CLASSIFIER_FEATURES = [
    "business_code",
    "invoice_currency",
    "document_type",
    "cust_payment_terms",
    "has_customer_payment_history",
    "invoice_year",
    "invoice_month",
    "invoice_day",
    "invoice_day_of_week",
    "payment_term_days",
    "posting_to_due_days",
    "is_due_date_anomaly",
    "customer_previous_invoice_count",
    "customer_previous_cleared_count",
    "customer_previous_late_rate",
    "customer_previous_avg_delay",
    "customer_previous_median_delay",
]

REGRESSOR_FEATURES = [
    "business_code",
    "invoice_currency",
    "document_type",
    "cust_payment_terms",
    "total_open_amount",
    "invoice_year",
    "invoice_month",
    "invoice_day",
    "invoice_day_of_week",
    "payment_term_days",
    "posting_to_due_days",
    "is_due_date_anomaly",
    "has_customer_payment_history",
    "customer_previous_invoice_count",
    "customer_previous_cleared_count",
    "customer_previous_late_rate",
    "customer_previous_avg_delay",
    "customer_previous_median_delay",
]


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

def load_models():

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(CLASSIFIER_PATH)

    if not REGRESSOR_PATH.exists():
        raise FileNotFoundError(REGRESSOR_PATH)

    classifier = joblib.load(CLASSIFIER_PATH)
    regressor = joblib.load(REGRESSOR_PATH)

    return classifier, regressor


# --------------------------------------------------
# LOAD OPEN INVOICES
# --------------------------------------------------

def load_open_invoices():

    df = pd.read_parquet(DATA_PATH)

    df = df[df["is_open"] == 1].copy()

    return df


# --------------------------------------------------
# GENERATE INVOICE PREDICTIONS
# --------------------------------------------------

def generate_invoice_predictions(df, classifier, regressor):

    missing_classifier = set(CLASSIFIER_FEATURES) - set(df.columns)
    missing_regressor = set(REGRESSOR_FEATURES) - set(df.columns)

    if missing_classifier or missing_regressor:
        raise ValueError(
            f"Missing classifier features: {sorted(missing_classifier)}; "
            f"Missing regressor features: {sorted(missing_regressor)}"
        )

    df = df.copy()

    classifier_data = df[CLASSIFIER_FEATURES]
    
    regressor_data = df[REGRESSOR_FEATURES]

    class_one_index = list(classifier.classes_).index(1)

    late_probabilities = classifier.predict_proba(
        classifier_data
    )[:, class_one_index]

    expected_delay = regressor.predict(regressor_data)

    df["late_payment_probability"] = late_probabilities

    # The regression target is non-negative delay after the due date.
    df["expected_delay_days"] = expected_delay.clip(min=0)

    return df


# --------------------------------------------------
# ASSIGN INVOICE RISK
# --------------------------------------------------

def assign_invoice_risk(probability):

    if pd.isna(probability) or not 0 <= probability <= 1:
        raise ValueError("Probability must be between 0 and 1.")

    if probability < LOW_RISK_THRESHOLD:
        return "LOW"

    elif probability < HIGH_RISK_THRESHOLD:
        return "MEDIUM"

    return "HIGH"


# --------------------------------------------------
# ADD RISK CATEGORIES
# --------------------------------------------------

def add_invoice_risk_categories(df):

    if "late_payment_probability" not in df.columns:
        raise ValueError(
            "late_payment_probability column is missing."
        )

    df = df.copy()

    df["invoice_risk"] = (
        df["late_payment_probability"].apply(assign_invoice_risk)
    )

    return df
