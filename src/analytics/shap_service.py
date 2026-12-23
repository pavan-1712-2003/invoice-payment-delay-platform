
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "random_forest_calibrated_corrected.joblib"
DATA_PATH = ROOT / "datasets" / "processed" / "invoices_features_all.parquet"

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


# Load the model, data and SHAP explainer only once.
@lru_cache(maxsize=1)
def load_shap_resources():

    classifier = joblib.load(MODEL_PATH)

    df = pd.read_parquet(DATA_PATH)
    open_invoices = df[df["is_open"] == 1].copy()

    if open_invoices.empty:
        raise ValueError("No open invoices found.")

    # Create consistent category mappings.
    category_maps = {}

    for column in CATEGORICAL_FEATURES:
        values = sorted(
            open_invoices[column].dropna().unique().tolist(),
            key=str
        )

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

        decoded = pd.DataFrame(data, columns=FEATURES)

        for column in CATEGORICAL_FEATURES:
            values = list(category_maps[column].keys())

            def decode(code):
                if code < 0:
                    return np.nan

                index = int(round(code))

                if index >= len(values):
                    return np.nan

                return values[index]

            decoded[column] = decoded[column].apply(decode)

        return decoded

    background = open_invoices[FEATURES].sample(
        n=min(25, len(open_invoices)),
        random_state=42
    )

    background_encoded = encode_features(background)

    class_one_index = list(classifier.classes_).index(1)

    def predict_overdue(data):

        decoded = decode_features(data)

        return classifier.predict_proba(
            decoded[FEATURES]
        )[:, class_one_index]

    explainer = shap.PermutationExplainer(
        predict_overdue,
        background_encoded
    )

    return (
        open_invoices,
        encode_features,
        predict_overdue,
        explainer
    )


def explain_invoice(invoice_id):

    (
        open_invoices,
        encode_features,
        predict_overdue,
        explainer
    ) = load_shap_resources()

    invoice = open_invoices[
        open_invoices["invoice_id"].astype(str) == str(invoice_id)
    ][FEATURES]

    if invoice.empty:
        raise ValueError(
            f"Open invoice {invoice_id} not found for SHAP explanation."
        )

    invoice_encoded = encode_features(invoice)

    np.random.seed(42)
    explanation = explainer(
        invoice_encoded,
        max_evals=175
    )

    # Generate local SHAP waterfall plot

    # Generate local SHAP waterfall and force plots
    import matplotlib.pyplot as plt

    output_dir = ROOT / "reports" / "week7"
    output_dir.mkdir(parents=True, exist_ok=True)

    local_explanation = explanation[0]

    # Waterfall plot
    shap.plots.waterfall(
        local_explanation,
        max_display=17,
        show=False
    )

    plt.savefig(
        output_dir / f"waterfall_invoice_{invoice_id}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Force plot
    shap.force_plot(
        local_explanation.base_values,
        local_explanation.values,
        local_explanation.data,
        feature_names=FEATURES,
        matplotlib=True,
        show=False
    )

    plt.savefig(
        output_dir / f"force_invoice_{invoice_id}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Prepare prediction and feature contributions
    prediction = float(predict_overdue(invoice_encoded)[0])
    baseline = float(explanation.base_values[0])
    shap_values = explanation.values[0]

    results = pd.DataFrame({
        "feature": FEATURES,
        "feature_value": invoice.iloc[0].values,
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
    feature_descriptions = {
       "customer_previous_late_rate":
    "The customer has historically paid late on approximately {value}% of previous invoices.",

        "customer_previous_median_delay":
            "The customer's typical historical payment delay is {value} days.",

        "customer_previous_avg_delay":
            "The customer's average historical payment delay is {value} days.",

        "payment_term_days":
            "This invoice has a payment term of {value} days.",

        "business_code":
            "The business unit code ({value}) contributes to the model's risk prediction.",

        "invoice_currency":
            "The invoice currency ({value}) contributes to the model's risk prediction.",

        "cust_payment_terms":
            "The customer's payment terms ({value}) contribute to the model's risk prediction."
    }
    top_features = []

    for _, row in results.head(5).iterrows():

        feature = row["feature"]

        value = (
            row["feature_value"].item()
            if isinstance(row["feature_value"], np.generic)
            else row["feature_value"]
        )

        description = feature_descriptions.get(
            feature,
            "This feature contributes to the model's risk prediction."
        )

        if feature == "customer_previous_late_rate":
            display_value = round(float(value) * 100, 1)
        elif isinstance(value, (int, float, np.number)):
            display_value = round(float(value), 2)

            if display_value.is_integer():
                display_value = int(display_value)

        else:
            display_value = value

        reason = description.format(value=display_value)

        top_features.append({
            "feature": feature,
            "value": value,
            "reason": reason,
            "shap_value": round(float(row["shap_value"]), 6),
            "direction": row["direction"]
        })

    return {
        "invoice_id": str(invoice_id),
        "baseline_probability": round(baseline, 6),
        "predicted_probability": round(prediction, 6),
        "top_reasons": top_features
    }