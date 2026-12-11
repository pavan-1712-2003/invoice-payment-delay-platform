
from pathlib import Path
import pandas as pd


OUTPUT_DIR = Path("reports/week6")
OUTPUT_FILE = OUTPUT_DIR / "customer_risk_scores.csv"


def assign_risk_category(score):
    if score < 30:
        return "LOW"
    elif score < 60:
        return "MEDIUM"
    return "HIGH"


def assign_history_confidence(invoice_count):
    if pd.isna(invoice_count) or invoice_count == 0:
        return "NO_HISTORY"
    elif invoice_count < 5:
        return "LOW_HISTORY"
    elif invoice_count < 20:
        return "MEDIUM_HISTORY"
    return "HIGH_HISTORY"


def generate_customer_risk_scores(df):

    required_columns = [
        "cust_number",
        "name_customer",
        "doc_id",
        "invoice_currency",
        "total_open_amount",
        "late_payment_probability",
        "expected_delay_days",
        "customer_previous_invoice_count",
        "customer_previous_late_rate",
        "customer_previous_avg_delay"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("No invoice records available.")

    if df["late_payment_probability"].isna().any():
        raise ValueError("Missing late-payment probabilities.")

    if not df["late_payment_probability"].between(0, 1).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    # Aggregate invoices by customer ID
    customer_summary = df.groupby("cust_number").agg(
        customer_name=("name_customer", "first"),
        customer_name_variants=("name_customer", "nunique"),
        invoice_currency=("invoice_currency", "first"),
        currency_count=("invoice_currency", "nunique"),
        open_invoice_count=("doc_id", "count"),
        outstanding_amount=("total_open_amount", "sum"),
        average_late_probability=(
            "late_payment_probability", "mean"
        ),
        average_expected_delay=("expected_delay_days", "mean"),
        historical_late_rate=(
            "customer_previous_late_rate", "mean"
        ),
        historical_avg_delay=(
            "customer_previous_avg_delay", "mean"
        ),
        previous_invoice_count=(
            "customer_previous_invoice_count", "max"
        )
    ).reset_index()

    # Validate currency consistency
    if (customer_summary["currency_count"] > 1).any():
        raise ValueError(
            "A customer has multiple currencies. "
            "Separate currency-level exposure before scoring."
        )

    # Customer behaviour risk score
    customer_summary["customer_risk_score"] = (
        customer_summary["average_late_probability"] * 100
    ).round(2)

    customer_summary["customer_risk_category"] = (
        customer_summary["customer_risk_score"]
        .apply(assign_risk_category)
    )

    # Exposure percentile within each currency
    customer_summary["exposure_percentile"] = (
        customer_summary.groupby("invoice_currency")[
            "outstanding_amount"
        ].rank(pct=True) * 100
    ).round(2)

    # Historical data confidence
    customer_summary["history_confidence"] = (
        customer_summary["previous_invoice_count"]
        .apply(assign_history_confidence)
    )

    # Mark missing historical information
    customer_summary["historical_data_available"] = (
        customer_summary["historical_late_rate"].notna()
        & customer_summary["historical_avg_delay"].notna()
    )

    # Sort highest-risk customers first
    customer_summary = customer_summary.sort_values(
        by="customer_risk_score",
        ascending=False
    )

    return customer_summary


def save_customer_risk_scores(customer_summary):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    customer_summary.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"Customer risk report saved: {OUTPUT_FILE}")
    print(f"Total customers: {len(customer_summary)}")


def main():

    input_file = Path(
        "reports/week6/invoice_predictions.csv"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {input_file}"
        )

    df = pd.read_csv(input_file)

    customer_summary = generate_customer_risk_scores(df)

    save_customer_risk_scores(customer_summary)

    print("\nCUSTOMER RISK DISTRIBUTION")
    print("--------------------------")

    print(
        customer_summary["customer_risk_category"]
        .value_counts()
    )

    print("\nHISTORY CONFIDENCE DISTRIBUTION")
    print("--------------------------------")

    print(
        customer_summary["history_confidence"]
        .value_counts()
    )


if __name__ == "__main__":
    main()
