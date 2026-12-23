
from pathlib import Path
import pandas as pd


PREDICTIONS_FILE = Path("reports/week6/invoice_predictions.csv")


def get_invoice_details(invoice_id):
    """
    Retrieve invoice details and existing predictions
    using the invoice ID.
    """

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Invoice predictions file not found: {PREDICTIONS_FILE}"
        )

    df = pd.read_csv(
        PREDICTIONS_FILE,
        dtype={"invoice_id": str}
    )

    invoice = df[
        df["invoice_id"] == str(invoice_id)
    ]

    if invoice.empty:
        raise ValueError(f"Invoice ID {invoice_id} not found.")

    # Convert the matching invoice into a dictionary.
    record = invoice.iloc[0].to_dict()

    # Replace NaN values with None for JSON compatibility.
    record = {
        key: None if pd.isna(value) else value
        for key, value in record.items()
    }

    return record
