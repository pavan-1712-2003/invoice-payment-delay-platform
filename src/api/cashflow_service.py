
from pathlib import Path
import pandas as pd

REPORT_DIR = Path("reports/week6")

FORECAST_FILE = REPORT_DIR / "cashflow_forecast.csv"
KPI_FILE = REPORT_DIR / "cashflow_kpis.csv"


def get_cashflow_forecast():

    if not FORECAST_FILE.exists():
        raise FileNotFoundError(
            f"Cashflow forecast not found: {FORECAST_FILE}"
        )

    if not KPI_FILE.exists():
        raise FileNotFoundError(
            f"Cashflow KPI report not found: {KPI_FILE}"
        )

    forecast = pd.read_csv(FORECAST_FILE)
    kpis = pd.read_csv(KPI_FILE)

    return {
        "forecast": forecast.to_dict(orient="records"),
        "kpis": kpis.to_dict(orient="records")
    }
