
from pathlib import Path
import pandas as pd

from src.analytics.customer_risk_scoring import (
    generate_customer_risk_scores
)


PREDICTIONS_FILE = Path("reports/week6/invoice_predictions.csv")


def get_customer_risk_scores():

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTIONS_FILE}"
        )

    invoice_predictions = pd.read_csv(PREDICTIONS_FILE)

    customer_scores = generate_customer_risk_scores(
        invoice_predictions
    )

    return customer_scores
