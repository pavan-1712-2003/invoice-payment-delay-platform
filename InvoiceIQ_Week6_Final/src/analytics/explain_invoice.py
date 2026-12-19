
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "random_forest_calibrated_corrected.joblib"
DATA_PATH = ROOT / "datasets" / "processed" / "invoices_features_all.parquet"

INVOICE_ID = 2960623488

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


# Load model and data
classifier = joblib.load(MODEL_PATH)
df = pd.read_parquet(DATA_PATH)

open_invoices = df[df["is_open"] == 1].copy()

invoice = open_invoices[
    open_invoices["invoice_id"] == INVOICE_ID
][FEATURES]

if invoice.empty:
    raise ValueError("Invoice not found in open invoices.")


# Create temporary numeric codes for categorical features
category_maps = {}

for column in CATEGORICAL_FEATURES:
    values = open_invoices[column].dropna().unique().tolist()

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
        values = list(category_maps[column].keys())

        decoded[column] = decoded[column].apply(
            lambda code: np.nan if code < 0
            else open_invoices[column].dropna().unique()[int(round(code))]
        )

    return decoded


# Select background invoices
background = open_invoices[FEATURES].sample(
    n=min(25, len(open_invoices)),
    random_state=42
)

background_encoded = encode_features(background)
invoice_encoded = encode_features(invoice)


# Explain calibrated overdue probability
class_one_index = list(classifier.classes_).index(1)


def predict_overdue(data):
    decoded = decode_features(data)

    return classifier.predict_proba(
        decoded[FEATURES]
    )[:, class_one_index]


# Generate Local SHAP explanation
explainer = shap.PermutationExplainer(
    predict_overdue,
    background_encoded
)

explanation = explainer(
    invoice_encoded,
    max_evals=175
)


# Display explanation
prediction = predict_overdue(invoice_encoded)[0]

base_value = float(explanation.base_values[0])
shap_values = explanation.values[0]

results = pd.DataFrame({
    "feature": FEATURES,
    "shap_value": shap_values
})

results["direction"] = results["shap_value"].apply(
    lambda value: "Increases risk" if value > 0
    else "Decreases risk" if value < 0
    else "No contribution"
)

results["absolute_impact"] = results["shap_value"].abs()

results = results.sort_values(
    "absolute_impact",
    ascending=False
)
# Save Local SHAP report
OUTPUT_DIR = ROOT / "reports" / "week7"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results["invoice_id"] = INVOICE_ID
results["baseline_probability"] = base_value
results["predicted_probability"] = prediction

output_path = OUTPUT_DIR / f"local_shap_invoice_{INVOICE_ID}.csv"

results.to_csv(output_path, index=False)

print("\nCSV report saved to:", output_path)

print("\nLOCAL SHAP EXPLANATION")
print("----------------------")
print("Invoice ID:", INVOICE_ID)
print(f"Baseline probability: {base_value:.4f}")
print(f"Predicted probability: {prediction:.4f}")

print("\nFeature contributions:")
print(
    results[
        ["feature", "shap_value", "direction"]
    ].to_string(index=False)
)

print("\nSHAP contribution total:", round(shap_values.sum(), 6))
print("Explanation completed.")
