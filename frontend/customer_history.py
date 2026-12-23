import pandas as pd


DATA_PATH = "datasets/processed/invoices_features_all.parquet"


def get_customer_history(customer_id, invoice_date):
    df = pd.read_parquet(DATA_PATH)

    invoice_date = pd.Timestamp(invoice_date)

    history = df[
        (df["cust_number"].astype(str) == str(customer_id))
        & (df["clear_date"].notna())
        & (df["clear_date"] < invoice_date)
        & (df["payment_delay_days"].notna())
        & (df["late_payment"].notna())
    ].copy()

    previous_invoice_count = (
        df[
            (df["cust_number"].astype(str) == str(customer_id))
            & (df["posting_date"] < invoice_date)
        ].shape[0]
    )

    previous_cleared_count = len(history)

    if previous_cleared_count == 0:
        late_rate = None
        avg_delay = None
        median_delay = None
    else:
        late_rate = float(history["late_payment"].mean())
        avg_delay = float(history["payment_delay_days"].mean())
        median_delay = float(history["payment_delay_days"].median())

    return {
        "has_customer_payment_history": int(previous_cleared_count > 0),
        "customer_previous_invoice_count": previous_invoice_count,
        "customer_previous_cleared_count": previous_cleared_count,
        "customer_previous_late_rate": late_rate,
        "customer_previous_avg_delay": avg_delay,
        "customer_previous_median_delay": median_delay,
    }
def get_customer_list():
    df = pd.read_parquet(
        DATA_PATH,
        columns=["cust_number"]
    )

    customers = (
        df["cust_number"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    return sorted(customers)