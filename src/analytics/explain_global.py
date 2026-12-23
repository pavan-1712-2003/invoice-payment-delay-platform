
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "random_forest_calibrated_corrected.joblib"
DATA_PATH = ROOT / "datasets" / "processed" / "invoices_features_all.parquet"

OUTPUT_DIR = ROOT / "reports" / "week7"

SAMPLE_SIZE = 100
BACKGROUND_SIZE = 25
RANDOM_STATE = 42


# --------------------------------------------------
# MODEL FEATURES
# --------------------------------------------------

FEATURES = [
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

CATEGORICAL_FEATURES = [
    "business_code",
    "invoice_currency",
    "document_type",
    "cust_payment_terms",
]


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

classifier = joblib.load(MODEL_PATH)

df = pd.read_parquet(DATA_PATH)

open_invoices = df[df["is_open"] == 1].copy()

if open_invoices.empty:
    raise ValueError("No open invoices found.")

missing = set(FEATURES) - set(open_invoices.columns)

if missing:
    raise ValueError(f"Missing features: {sorted(missing)}")


# --------------------------------------------------
# CREATE CATEGORICAL ENCODING
# --------------------------------------------------
category_values = {}
category_maps = {}

for column in CATEGORICAL_FEATURES:

    values = sorted(
        open_invoices[column].dropna().unique().tolist(),
        key=str
    )

    category_values[column] = values

    category_maps[column] = {
        str(value): index
        for index, value in enumerate(values)
    }
def encode_features(data):

    encoded = data[FEATURES].copy()

    for column in CATEGORICAL_FEATURES:

        mapping = category_maps[column]

        encoded[column] = encoded[column].apply(
            lambda value: -1 if pd.isna(value)
            else mapping[str(value)]
        )

    return encoded.astype(float).to_numpy()


def decode_features(data):

    decoded = pd.DataFrame(
        data,
        columns=FEATURES
    )

    for column in CATEGORICAL_FEATURES:

        values = category_values[column]

        decoded[column] = decoded[column].apply(
            lambda code: np.nan if code < 0
            else values[int(round(code))]
        )

    return decoded


# --------------------------------------------------
# SELECT SAMPLES
# --------------------------------------------------

background = open_invoices[FEATURES].sample(
    n=min(BACKGROUND_SIZE, len(open_invoices)),
    random_state=RANDOM_STATE
)

global_sample = open_invoices[FEATURES].sample(
    n=min(SAMPLE_SIZE, len(open_invoices)),
    random_state=RANDOM_STATE + 1
)

background_encoded = encode_features(background)
sample_encoded = encode_features(global_sample)


# --------------------------------------------------
# DEFINE CALIBRATED MODEL PREDICTION
# --------------------------------------------------

class_one_index = list(classifier.classes_).index(1)


def predict_overdue(data):

    decoded = decode_features(data)

    return classifier.predict_proba(
        decoded[FEATURES]
    )[:, class_one_index]


# --------------------------------------------------
# GENERATE GLOBAL SHAP VALUES
# --------------------------------------------------

explainer = shap.PermutationExplainer(
    predict_overdue,
    background_encoded,
    seed=RANDOM_STATE
)

explanation = explainer(
    sample_encoded,
    max_evals=175
)


# --------------------------------------------------
# CALCULATE GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

shap_values = explanation.values

importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
    "mean_shap": shap_values.mean(axis=0)
})

importance = importance.sort_values(
    "mean_absolute_shap",
    ascending=False
)

importance["rank"] = range(1, len(importance) + 1)


# --------------------------------------------------
# SAVE GLOBAL SHAP CSV
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT_DIR / "global_shap_feature_importance.csv"

importance.to_csv(csv_path, index=False)


# --------------------------------------------------
# CREATE GLOBAL SHAP CHART
# --------------------------------------------------

top_features = importance.head(10).sort_values(
    "mean_absolute_shap"
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["feature"],
    top_features["mean_absolute_shap"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")
plt.title("InvoiceIQ - Global SHAP Feature Importance")

plt.tight_layout()

chart_path = OUTPUT_DIR / "global_shap_feature_importance.png"

plt.savefig(chart_path, dpi=300, bbox_inches="tight")

plt.close()
# --------------------------------------------------
# CREATE GLOBAL SHAP SUMMARY PLOT
# --------------------------------------------------

summary_path = OUTPUT_DIR / "global_shap_summary.png"

shap.summary_plot(
    explanation.values,
    global_sample[FEATURES],
    show=False,
    max_display=17
)

plt.tight_layout()

plt.savefig(
    summary_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()
print("Summary plot saved:", summary_path)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nGLOBAL SHAP EXPLANATION")
print("-----------------------")

print("Total open invoices:", len(open_invoices))
print("Invoices explained:", len(global_sample))
print("Background invoices:", len(background))

print("\nTop 10 influential features:")

print(
    importance[
        ["rank", "feature", "mean_absolute_shap"]
    ].head(10).to_string(index=False)
)

print("\nCSV saved:", csv_path)
print("Chart saved:", chart_path)

print("\nGlobal SHAP completed successfully.")
