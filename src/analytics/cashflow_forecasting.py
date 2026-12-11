
from pathlib import Path
import pandas as pd


# =====================================================
# CONFIGURATION
# =====================================================

DATA_PATH = Path(
    "datasets/processed/invoices_features_all.parquet"
)

OUTPUT_DIR = Path("reports/week6")

AS_OF_DATE = pd.Timestamp("2020-02-22")

HORIZONS = [30, 60, 90]

SCENARIOS = ["worst", "expected", "best"]

BUCKETS = [
    "NOT_DUE",
    "0_30_DAYS",
    "31_60_DAYS",
    "61_PLUS_DAYS"
]

HISTORICAL_SNAPSHOT_DATES = [
    "2019-01-31",
    "2019-02-28",
    "2019-03-31",
    "2019-04-30",
    "2019-05-31",
    "2019-06-30",
    "2019-07-31",
    "2019-08-31",
    "2019-09-30",
    "2019-10-31",
    "2019-11-30",
    "2019-12-31"
]


# =====================================================
# LOAD DATA
# =====================================================

def load_data():

    df = pd.read_parquet(DATA_PATH)

    date_columns = [
        "posting_date",
        "clear_date",
        "due_in_date"
    ]

    for column in date_columns:
        df[column] = pd.to_datetime(df[column])

    return df


# =====================================================
# IDENTIFY UNPAID INVOICES AT A SNAPSHOT DATE
# =====================================================

def get_unpaid_snapshot(df, snapshot_date):

    snapshot = df[
        (df["posting_date"] <= snapshot_date)
        & (
            df["clear_date"].isna()
            | (df["clear_date"] > snapshot_date)
        )
        & df["due_in_date"].notna()
        & df["total_open_amount"].notna()
    ].copy()

    return snapshot


# =====================================================
# CLASSIFY OVERDUE INVOICES
# =====================================================

def assign_overdue_bucket(snapshot, snapshot_date):

    overdue_days = (
        snapshot_date - snapshot["due_in_date"]
    ).dt.days

    snapshot["overdue_bucket"] = pd.cut(
        overdue_days,
        bins=[
            float("-inf"),
            -1,
            30,
            60,
            float("inf")
        ],
        labels=BUCKETS
    )

    return snapshot


# =====================================================
# BUILD HISTORICAL COLLECTION RATE DATA
# =====================================================

def build_historical_collection_rates(df):

    records = []

    for date_string in HISTORICAL_SNAPSHOT_DATES:

        snapshot_date = pd.Timestamp(date_string)

        snapshot = get_unpaid_snapshot(
            df,
            snapshot_date
        )

        snapshot = assign_overdue_bucket(
            snapshot,
            snapshot_date
        )

        for horizon in HORIZONS:

            deadline = (
                snapshot_date
                + pd.Timedelta(days=horizon)
            )

            snapshot["collected_within_horizon"] = (
                snapshot["clear_date"].notna()
                & (snapshot["clear_date"] <= deadline)
            )

            # Overall historical collection rate
            if len(snapshot) > 0:

                records.append({
                    "snapshot_date": snapshot_date,
                    "horizon_days": horizon,
                    "overdue_bucket": "ALL",
                    "invoice_count": len(snapshot),
                    "collected_count": int(
                        snapshot["collected_within_horizon"].sum()
                    ),
                    "collection_rate": (
                        snapshot["collected_within_horizon"].mean()
                    )
                })

            # Collection rates by overdue bucket
            grouped = snapshot.groupby(
                "overdue_bucket",
                observed=True
            )

            for bucket, group in grouped:

                records.append({
                    "snapshot_date": snapshot_date,
                    "horizon_days": horizon,
                    "overdue_bucket": str(bucket),
                    "invoice_count": len(group),
                    "collected_count": int(
                        group["collected_within_horizon"].sum()
                    ),
                    "collection_rate": (
                        group["collected_within_horizon"].mean()
                    )
                })

    rates = pd.DataFrame(records)

    if rates.empty:
        raise ValueError(
            "No historical collection rates could be calculated."
        )

    return rates


# =====================================================
# CALCULATE WORST, EXPECTED AND BEST PROBABILITIES
# =====================================================

def calculate_scenario_probabilities(rates):

    probability_records = []

    for horizon in HORIZONS:

        for bucket in BUCKETS:

            selected = rates[
                (rates["horizon_days"] == horizon)
                & (rates["overdue_bucket"] == bucket)
                & (rates["invoice_count"] >= 20)
            ]

            # Require at least three historical monthly snapshots
            # Otherwise use the overall historical collection rates.
            if selected["snapshot_date"].nunique() < 3:

                selected = rates[
                    (rates["horizon_days"] == horizon)
                    & (rates["overdue_bucket"] == "ALL")
                    & (rates["invoice_count"] >= 20)
                ]

            if selected["snapshot_date"].nunique() < 3:
                raise ValueError(
                    f"Insufficient historical data for "
                    f"{bucket}, {horizon} days."
                )

            probabilities = selected[
                "collection_rate"
            ].quantile([0.10, 0.50, 0.90])

            probability_records.append({
                "horizon_days": horizon,
                "overdue_bucket": bucket,
                "worst_probability": probabilities.loc[0.10],
                "expected_probability": probabilities.loc[0.50],
                "best_probability": probabilities.loc[0.90],
                "calibration_months": (
                    selected["snapshot_date"].nunique()
                ),
                "calibration_invoices": (
                    selected["invoice_count"].sum()
                )
            })

    return pd.DataFrame(probability_records)


# =====================================================
# PREPARE FORECAST FOR FEBRUARY 2020
# =====================================================

def generate_forecast(
    snapshot,
    scenario_probabilities
):

    forecast = snapshot.copy()

    for horizon in HORIZONS:

        for scenario in SCENARIOS:

            probability_column = (
                f"{scenario}_probability"
            )

            output_column = (
                f"p{horizon}_{scenario}"
            )

            lookup = scenario_probabilities[
                scenario_probabilities["horizon_days"]
                == horizon
            ].set_index("overdue_bucket")[probability_column]

            forecast[output_column] = (
                forecast["overdue_bucket"]
                .astype(str)
                .map(lookup)
            )

            if forecast[output_column].isna().any():
                raise ValueError(
                    f"Missing probabilities for {output_column}"
                )

    return forecast


# =====================================================
# AGGREGATE FORECAST AMOUNTS BY CURRENCY
# =====================================================

def build_forecast_summary(forecast):

    records = []

    for currency, group in forecast.groupby(
        "invoice_currency"
    ):

        for horizon in HORIZONS:

            for scenario in SCENARIOS:

                probability_column = (
                    f"p{horizon}_{scenario}"
                )

                expected_amount = (
                    group["total_open_amount"]
                    * group[probability_column]
                ).sum()

                expected_invoice_count = (
                    group[probability_column].sum()
                )

                records.append({
                    "currency": currency,
                    "horizon_days": horizon,
                    "scenario": scenario,
                    "outstanding_amount": (
                        group["total_open_amount"].sum()
                    ),
                    "estimated_collection_amount": (
                        expected_amount
                    ),
                    "estimated_collection_invoice_count": (
                        expected_invoice_count
                    )
                })

    return pd.DataFrame(records)


# =====================================================
# HISTORICAL BACKTEST
# =====================================================

def build_backtest(forecast):

    records = []

    for currency, group in forecast.groupby(
        "invoice_currency"
    ):

        for horizon in HORIZONS:

            deadline = (
                AS_OF_DATE
                + pd.Timedelta(days=horizon)
            )

            actual_collected = group[
                group["clear_date"].notna()
                & (group["clear_date"] <= deadline)
            ]

            expected_amount = (
                group["total_open_amount"]
                * group[f"p{horizon}_expected"]
            ).sum()

            actual_amount = (
                actual_collected["total_open_amount"].sum()
            )

            actual_count = len(actual_collected)

            records.append({
                "currency": currency,
                "horizon_days": horizon,
                "starting_invoice_count": len(group),
                "actual_collected_invoice_count": actual_count,
                "actual_collection_rate": (
                    actual_count / len(group)
                    if len(group) else 0
                ),
                "forecast_expected_amount": expected_amount,
                "actual_collected_amount": actual_amount,
                "forecast_error": (
                    expected_amount - actual_amount
                )
            })

    return pd.DataFrame(records)


# =====================================================
# CUSTOMER RISK KPI
# =====================================================

def load_high_risk_customer_counts():

    customer_file = (
        OUTPUT_DIR / "customer_risk_scores.csv"
    )

    if not customer_file.exists():
        return None

    customers = pd.read_csv(customer_file)

    high_risk = customers[
        customers["customer_risk_category"] == "HIGH"
    ]

    return (
        high_risk.groupby("invoice_currency")
        .size()
        .to_dict()
    )


# =====================================================
# CASH-FLOW KPI SUMMARY
# =====================================================

def build_kpis(
    forecast_summary,
    snapshot
):

    records = []

    high_risk_counts = (
        load_high_risk_customer_counts()
    )

    for currency, group in snapshot.groupby(
        "invoice_currency"
    ):

        currency_forecast = forecast_summary[
            forecast_summary["currency"] == currency
        ]

        expected_30 = currency_forecast[
            (currency_forecast["horizon_days"] == 30)
            & (currency_forecast["scenario"] == "expected")
        ]["estimated_collection_amount"].iloc[0]

        expected_90 = currency_forecast[
            (currency_forecast["horizon_days"] == 90)
            & (currency_forecast["scenario"] == "expected")
        ]["estimated_collection_amount"].iloc[0]

        records.append({
            "currency": currency,
            "open_invoice_count": len(group),
            "outstanding_amount": (
                group["total_open_amount"].sum()
            ),
            "expected_30_day_collections": expected_30,
            "expected_90_day_collections": expected_90,
            "high_risk_customer_count": (
                high_risk_counts.get(currency, 0)
                if high_risk_counts is not None
                else None
            )
        })

    return pd.DataFrame(records)


# =====================================================
# MAIN EXECUTION
# =====================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLOADING DATA")
    print("------------")

    df = load_data()

    print("Total historical invoices:", len(df))

    # Historical calibration
    print("\nBUILDING HISTORICAL COLLECTION RATES")
    print("-------------------------------------")

    historical_rates = (
        build_historical_collection_rates(df)
    )

    historical_rates.to_csv(
        OUTPUT_DIR / "historical_collection_rates.csv",
        index=False
    )

    scenario_probabilities = (
        calculate_scenario_probabilities(
            historical_rates
        )
    )

    scenario_probabilities.to_csv(
        OUTPUT_DIR / "collection_scenario_probabilities.csv",
        index=False
    )

    print(
        scenario_probabilities.round(3).to_string(
            index=False
        )
    )

    # February 2020 snapshot
    print("\nBUILDING FEBRUARY 2020 SNAPSHOT")
    print("--------------------------------")

    snapshot = get_unpaid_snapshot(
        df,
        AS_OF_DATE
    )

    snapshot = assign_overdue_bucket(
        snapshot,
        AS_OF_DATE
    )

    print("Snapshot date:", AS_OF_DATE.date())
    print("Unpaid invoices:", len(snapshot))

    print("\nOutstanding amount by currency:")

    print(
        snapshot.groupby("invoice_currency")[
            "total_open_amount"
        ].sum().round(2)
    )

    # Forecast
    print("\nGENERATING CASH-FLOW FORECAST")
    print("-----------------------------")

    forecast = generate_forecast(
        snapshot,
        scenario_probabilities
    )

    forecast_summary = build_forecast_summary(
        forecast
    )

    forecast_summary.to_csv(
        OUTPUT_DIR / "cashflow_forecast.csv",
        index=False
    )

    # Backtest
    print("\nRUNNING HISTORICAL BACKTEST")
    print("---------------------------")

    backtest = build_backtest(
        forecast
    )

    backtest.to_csv(
        OUTPUT_DIR / "cashflow_backtest.csv",
        index=False
    )

    # KPIs
    kpis = build_kpis(
        forecast_summary,
        snapshot
    )

    kpis.to_csv(
        OUTPUT_DIR / "cashflow_kpis.csv",
        index=False
    )

    # Save invoice-level forecast
    forecast.to_csv(
        OUTPUT_DIR / "cashflow_invoice_predictions.csv",
        index=False
    )

    # Display results
    print("\nCASH-FLOW FORECAST")
    print("------------------")

    print(
        forecast_summary.round(2).to_string(
            index=False
        )
    )

    print("\nHISTORICAL BACKTEST RESULTS")
    print("---------------------------")

    print(
        backtest.round(2).to_string(
            index=False
        )
    )

    print("\nCASH-FLOW KPIs")
    print("--------------")

    print(
        kpis.round(2).to_string(
            index=False
        )
    )

    print("\nOUTPUT FILES")
    print("------------")

    print("1. historical_collection_rates.csv")
    print("2. collection_scenario_probabilities.csv")
    print("3. cashflow_invoice_predictions.csv")
    print("4. cashflow_forecast.csv")
    print("5. cashflow_backtest.csv")
    print("6. cashflow_kpis.csv")

    print("\nCASH-FLOW FORECAST COMPLETED")


if __name__ == "__main__":
    main()
