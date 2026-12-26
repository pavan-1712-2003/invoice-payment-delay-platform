from datetime import date
import requests
import streamlit as st

API_URL = "https://invoice-payment-delay-platform.onrender.com"

PAYMENT_TERMS = [
    "BR12", "BR56", "C106", "CA10", "CA30", "CAB1", "CAX2",
    "NA10", "NA25", "NA31", "NA32", "NA38", "NA3B", "NA3F",
    "NA84", "NA8Q", "NA9X", "NAA8", "NAAW", "NAAX", "NAB1",
    "NABD", "NABG", "NAC6", "NACB", "NAD1", "NAD4", "NAD5",
    "NAD8", "NAG2", "NAGD", "NAH4", "NAM1", "NAM2", "NAM3",
    "NAM4", "NATH", "NATJ", "NATK", "NATL", "NATM", "NAU5",
    "NAUP", "NAUY", "NAUZ", "NAV2", "NAV9", "NAVC", "NAVD",
    "NAVE", "NAVF", "NAVL", "NAVM", "NAVQ", "NAVR", "NAWM",
    "NAWN", "NAWP", "NAX2"
]

st.set_page_config(
    page_title="InvoiceIQ | Live Demo",
    page_icon="📊",
    layout="centered"
)

st.title("📊 InvoiceIQ")
st.subheader("Invoice Payment Delay Prediction")

st.write(
    "An AI/ML platform that predicts invoice late-payment "
    "probability and expected payment delay."
)

st.markdown("---")

st.subheader("Live API Status")

try:
    health = requests.get(f"{API_URL}/health", timeout=30)
    if health.status_code == 200:
        st.success("InvoiceIQ API is online")
    else:
        st.error("API health check failed")
except requests.RequestException:
    st.error("Unable to connect to the prediction API")

st.markdown("---")
st.subheader("Try the Live Prediction")
st.caption("Enter invoice information and submit to receive a prediction.")

with st.form("invoice_prediction_form"):

    st.markdown("**Invoice Information**")

    business_code = st.selectbox(
        "Business Code",
        ["CA02", "U001", "U002", "U005", "U007", "U013"]
    )

    invoice_currency = st.selectbox(
        "Invoice Currency", ["USD", "CAD"]
    )

    document_type = st.selectbox(
        "Document Type", ["RV", "X2"]
    )

    cust_payment_terms = st.selectbox(
        "Customer Payment Terms", PAYMENT_TERMS
    )

    total_open_amount = st.number_input(
        "Invoice Amount",
        min_value=0.0,
        max_value=1_000_000_000_000.0,
        value=1000.0
    )

    invoice_date = st.date_input(
        "Invoice Date",
        value=date(2020, 2, 22),
        min_value=date(1900, 1, 1),
        max_value=date(2100, 12, 31)
    )

    st.markdown("**Payment Information**")

    payment_term_days = st.number_input(
        "Payment Term Days", 0, 365, 30
    )

    posting_to_due_days = st.number_input(
        "Posting to Due Days", -365, 365, 30
    )

    is_due_date_anomaly = st.selectbox(
        "Is Due Date Anomaly?", [0, 1]
    )

    st.markdown("**Customer Payment History**")

    has_history = st.selectbox(
        "Has Customer Payment History?", [0, 1]
    )

    previous_invoices = st.number_input(
        "Previous Invoice Count", 0, 1_000_000, 0
    )

    previous_cleared = st.number_input(
        "Previous Cleared Invoice Count", 0, 1_000_000, 0
    )

    previous_late_rate = st.number_input(
        "Previous Late Payment Rate",
        0.0, 1.0, 0.0
    )

    previous_avg_delay = st.number_input(
        "Previous Average Delay (Days)",
        -3650.0, 3650.0, 0.0
    )

    previous_median_delay = st.number_input(
        "Previous Median Delay (Days)",
        -3650.0, 3650.0, 0.0
    )

    submitted = st.form_submit_button(
        "Predict Invoice Risk",
        use_container_width=True
    )

if submitted:

    payload = {
        "business_code": business_code,
        "invoice_currency": invoice_currency,
        "document_type": document_type,
        "cust_payment_terms": cust_payment_terms,
        "total_open_amount": total_open_amount,
        "invoice_year": invoice_date.year,
        "invoice_month": invoice_date.month,
        "invoice_day": invoice_date.day,
        "invoice_day_of_week": invoice_date.weekday(),
        "payment_term_days": payment_term_days,
        "posting_to_due_days": posting_to_due_days,
        "is_due_date_anomaly": is_due_date_anomaly,
        "has_customer_payment_history": has_history,
        "customer_previous_invoice_count": previous_invoices,
        "customer_previous_cleared_count": previous_cleared,
        "customer_previous_late_rate": previous_late_rate,
        "customer_previous_avg_delay": previous_avg_delay,
        "customer_previous_median_delay": previous_median_delay
    }

    if previous_cleared > previous_invoices:
        st.error("Cleared invoices cannot exceed previous invoices.")

    elif has_history == 0 and (
        previous_invoices > 0 or previous_cleared > 0
        or previous_late_rate != 0
        or previous_avg_delay != 0
        or previous_median_delay != 0
    ):
        st.error("Set all customer history values to zero when history is unavailable.")

    elif has_history == 1 and previous_invoices == 0:
        st.error("Previous invoice count must be at least 1 when history is available.")

    elif previous_cleared == 0 and (
        previous_late_rate != 0
        or previous_avg_delay != 0
        or previous_median_delay != 0
    ):
        st.error("Historical delay values must be zero when no invoices were cleared.")

    else:
        try:
            with st.spinner("Predicting invoice payment risk..."):
                response = requests.post(
                    f"{API_URL}/predict/invoice-risk",
                    json=payload,
                    timeout=60
                )

            if response.status_code == 200:
                result = response.json()

                st.markdown("---")
                st.subheader("Prediction Results")

                st.metric(
                    "Late Payment Probability",
                    f"{result['late_payment_probability']:.2%}"
                )

                st.metric(
                    "Expected Payment Delay",
                    f"{result['expected_delay_days']:.2f} days"
                )

                risk = result["invoice_risk"]

                if risk == "HIGH":
                    st.error(f"Invoice Risk: {risk}")
                elif risk == "MEDIUM":
                    st.warning(f"Invoice Risk: {risk}")
                else:
                    st.success(f"Invoice Risk: {risk}")

            else:
                st.error(f"API returned HTTP {response.status_code}")
                st.code(response.text)

        except requests.RequestException as error:
            st.error(f"Prediction request failed: {error}")

st.markdown("---")
st.subheader("About the Project")

st.write(
    "InvoiceIQ was developed as an AI/ML internship project. "
    "It uses machine learning to estimate late-payment probability "
    "and expected payment delay."
)

st.markdown(
    "[View Source Code on GitHub](https://github.com/pavan-1712-2003/invoice-payment-delay-platform)"
)
