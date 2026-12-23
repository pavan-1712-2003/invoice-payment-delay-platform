
from src.analytics.invoice_risk_scoring import (
    load_models,
    generate_invoice_predictions,
    add_invoice_risk_categories,
)

# Load trained models once when the API starts
classifier, regressor = load_models()


def predict_invoice(data):
    """
    Generate overdue probability, expected delay,
    and risk category for one invoice.
    """

    import pandas as pd

    # Convert input dictionary into a DataFrame
    invoice_df = pd.DataFrame([data])

    # Generate predictions using existing project logic
    result = generate_invoice_predictions(
        invoice_df,
        classifier,
        regressor
    )

    # Add LOW, MEDIUM, HIGH risk category
    result = add_invoice_risk_categories(result)

    # Return API-friendly output
    return {
        "late_payment_probability": round(
            float(result["late_payment_probability"].iloc[0]), 4
        ),
        "expected_delay_days": round(
            float(result["expected_delay_days"].iloc[0]), 2
        ),
        "invoice_risk": result["invoice_risk"].iloc[0]
    }
