import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests
import streamlit as st
from datetime import date

from frontend.customer_history import (
    get_customer_history,
    get_customer_list
)

# FastAPI backend URL
API_URL = "https://invoice-payment-delay-api.onrender.com"

def check_api_status():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        return response.status_code == 200

    except requests.RequestException:
        return False
def get_invoice_options():
    import pandas as pd

    df = pd.read_parquet(
        "datasets/processed/invoices_features_all.parquet"
    )

    return {
        "business_codes": sorted(df["business_code"].dropna().unique().tolist()),
        "currencies": sorted(df["invoice_currency"].dropna().unique().tolist()),
        "document_types": sorted(df["document_type"].dropna().unique().tolist()),
        "payment_terms": sorted(df["cust_payment_terms"].dropna().unique().tolist()),
    }

# Page configuration
st.set_page_config(
    page_title="InvoiceIQ | Invoice Intelligence",
    page_icon="📊",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
    :root { color-scheme: light; }
    .stApp {
        background: #f4f7fb;
        color: #172b4d;
    }
    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, .94);
        border-bottom: 1px solid #e5ebf3;
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e4eaf2;
        box-shadow: 4px 0 18px rgba(27, 55, 90, .035);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #64748b;
    }
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 5px;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        border-radius: 9px;
        padding: 9px 11px;
        margin: 2px 0;
        color: #334155;
        font-weight: 550;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #eff6ff;
    }
    .block-container {
        padding-top: 1.65rem;
        padding-bottom: 3rem;
        max-width: 1480px;
    }
    .dashboard-title {
        font-size: clamp(2rem, 4vw, 2.65rem);
        line-height: 1.12;
        font-weight: 800;
        letter-spacing: -1.1px;
        color: #102a56;
    }
    .dashboard-subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-top: .4rem;
    }
    h1, h2, h3, h4 {
        color: #16345c !important;
        letter-spacing: -.3px;
    }
    p, li, label, [data-testid="stMarkdownContainer"] {
        color: #334155;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e3eaf3;
        border-radius: 13px;
        padding: 16px 18px;
        box-shadow: 0 3px 12px rgba(27, 55, 90, .045);
    }
    [data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-size: .86rem;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #123b70 !important;
        font-weight: 750;
    }
    [data-testid="stMetricDelta"] {
        font-size: .8rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-color: #e3eaf3;
        border-radius: 13px;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        border: 1px solid #1d5fbf;
        border-radius: 8px;
        background: #1d5fbf;
        color: #ffffff;
        font-weight: 650;
        min-height: 2.65rem;
        transition: all .16s ease;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: #174f9f;
        border-color: #174f9f;
        color: #ffffff;
        box-shadow: 0 4px 12px rgba(29, 95, 191, .18);
    }
    input, textarea, [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border-color: #d7e1ee !important;
        border-radius: 8px !important;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background: #ffffff;
        border: 1px solid #e3eaf3;
        border-radius: 11px;
        overflow: hidden;
    }
    [data-testid="stAlert"] {
        border-radius: 10px;
    }
    [data-testid="stProgressBar"] > div > div {
        background: #2672ce;
    }
    [data-testid="stCaptionContainer"], .stCaption {
        color: #718096;
    }
    hr {
        border-color: #e3eaf3;
    }
    /* Keep charts and form sections visually separated without heavy decoration. */
    [data-testid="stPlotlyChart"], [data-testid="stArrowVegaLiteChart"],
    [data-testid="stVegaLiteChart"] {
        background: #ffffff;
        border: 1px solid #e7edf5;
        border-radius: 12px;
        padding: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="dashboard-title">InvoiceIQ</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Invoice Payment Delay & Cash-Flow Intelligence Platform'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# Sidebar navigation
st.sidebar.title("InvoiceIQ")
st.sidebar.caption("AI-powered invoice intelligence")

page_icons = {
    "Dashboard": "🏠",
    "Invoice Risk": "🧾",
    "Customer Risk": "👥",
    "Cash Flow Forecast": "💹",
    "Explainable AI": "🧠",
}

page = st.sidebar.radio(
    "NAVIGATION",
    list(page_icons.keys()),
    format_func=lambda item: f"{page_icons[item]}  {item}",
)

# Dashboard page

# Dashboard page
if page == "Dashboard":

    st.subheader("📊 InvoiceIQ Platform Overview")

    st.caption(
        "Historical invoice intelligence and cash-flow analytics "
        "served through the FastAPI backend."
    )

    # 1. Check API connection
    api_online = check_api_status()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Platform Status", "Online")
    col2.metric("ML Models", "Available")
    col3.metric(
        "API Status",
        "Online" if api_online else "Offline"
    )
    col4.metric("Frontend", "Active")

    st.divider()

    if not api_online:
        st.error(
            "FastAPI is unavailable. Start the backend to load "
            "dashboard business metrics."
        )

    else:

        # 2. Fetch customer risk data
        try:
            with st.spinner("Loading customer risk analytics..."):
                customer_response = requests.get(
                    f"{API_URL}/customers/risk",
                    timeout=30
                )

            customer_response.raise_for_status()
            customer_data = customer_response.json()

            customers = customer_data.get("customers", [])

            if not isinstance(customers, list):
                st.error("Invalid customer risk API response.")
                customers = []

        except requests.RequestException as error:
            st.error(f"Customer Risk API error: {error}")
            customers = []
            customer_data = {}

        except (ValueError, TypeError) as error:
            st.error(f"Could not process customer data: {error}")
            customers = []
            customer_data = {}

        # 3. Fetch cash-flow data
        try:
            with st.spinner("Loading cash-flow analytics..."):
                cashflow_response = requests.get(
                    f"{API_URL}/cashflow",
                    timeout=30
                )

            cashflow_response.raise_for_status()
            cashflow_data = cashflow_response.json()

            cashflow_kpis = cashflow_data.get("kpis", [])

            if not isinstance(cashflow_kpis, list):
                st.error("Invalid cash-flow KPI response.")
                cashflow_kpis = []

        except requests.RequestException as error:
            st.error(f"Cash Flow API error: {error}")
            cashflow_kpis = []

        except (ValueError, TypeError) as error:
            st.error(f"Could not process cash-flow data: {error}")
            cashflow_kpis = []

        # 4. Customer risk overview
        st.markdown("### 🎯 Customer Risk Overview")

        if customers:

            total_customers = customer_data.get(
                "total_customers",
                len(customers)
            )

            high_count = sum(
                1 for customer in customers
                if customer.get("customer_risk_category") == "HIGH"
            )

            medium_count = sum(
                1 for customer in customers
                if customer.get("customer_risk_category") == "MEDIUM"
            )

            low_count = sum(
                1 for customer in customers
                if customer.get("customer_risk_category") == "LOW"
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Customers", f"{total_customers:,}")
            col2.metric("High Risk", f"{high_count:,}")
            col3.metric("Medium Risk", f"{medium_count:,}")
            col4.metric("Low Risk", f"{low_count:,}")

            risk_chart_data = {
                "Risk Category": ["HIGH", "MEDIUM", "LOW"],
                "Customer Count": [
                    high_count,
                    medium_count,
                    low_count
                ]
            }

            st.bar_chart(
                risk_chart_data,
                x="Risk Category",
                y="Customer Count"
            )

        else:
            st.warning("No customer risk records are available.")

        st.divider()

        # 5. Cash-flow overview by currency
        st.markdown("### 💰 Cash Flow Overview")

        if cashflow_kpis:

            for kpi in cashflow_kpis:

                currency = kpi.get("currency", "Unknown")

                st.markdown(f"#### {currency}")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Open Invoices",
                    f"{int(kpi.get('open_invoice_count', 0)):,}"
                )

                col2.metric(
                    "Outstanding Amount",
                    f"{currency} "
                    f"{kpi.get('outstanding_amount', 0):,.2f}"
                )

                col3.metric(
                    "Expected 30-Day Collections",
                    f"{currency} "
                    f"{kpi.get('expected_30_day_collections', 0):,.2f}"
                )

                col4.metric(
                    "Expected 90-Day Collections",
                    f"{currency} "
                    f"{kpi.get('expected_90_day_collections', 0):,.2f}"
                )

                st.caption(
                    "High-risk customers: "
                    f"{int(kpi.get('high_risk_customer_count', 0)):,}"
                )

        else:
            st.warning("No cash-flow KPI records are available.")

        st.divider()

        # 6. Data source information
        st.markdown("### 🔌 Data Sources")

        st.success(
            "Customer Risk: Connected to FastAPI /customers/risk"
        )

        st.success(
            "Cash Flow: Connected to FastAPI /cashflow"
        )

        st.info(
            "The underlying invoice dataset covers 2018–2020. "
            "These figures represent historical analytical estimates, "
            "not current 2026 financial forecasts."
        )



elif page == "Invoice Risk":
    st.subheader("🧾 Invoice Risk Prediction")

    st.write(
        "Enter invoice details to estimate late-payment "
        "probability and expected payment delay."
    )

    options = get_invoice_options()

    with st.form("invoice_prediction_form"):

        st.markdown("### 🧾 Invoice Information")

        col1, col2 = st.columns(2)

        with col1:
            business_code = st.selectbox(
                "Business Code",
                options["business_codes"]
            )

            invoice_currency = st.selectbox(
                "Invoice Currency",
                options["currencies"]
            )

            document_type = st.selectbox(
                "Document Type",
                options["document_types"]
            )

            payment_terms = st.selectbox(
                "Payment Terms",
                options["payment_terms"]
            )

        with col2:
            invoice_date = st.date_input(
                "Invoice Date",
                value=date(2020, 5, 22)
            )

            baseline_create_date = st.date_input(
                "Baseline Creation Date",
                value=invoice_date
            )

            due_in_date = st.date_input(
                "Due Date",
                value=invoice_date
            )

        st.markdown("### 👤 Customer Information")

        customer_list = get_customer_list()

        customer_id = st.selectbox(
            "Select Customer",
            customer_list
        )

        total_open_amount = st.number_input(
            "Open Invoice Amount",
            min_value=0.0,
            value=1000.0,
            step=100.0
        )

        submitted = st.form_submit_button(
            "Predict Invoice Risk",
            use_container_width=True
        )

    if submitted:

        # 1. Calculate invoice date features
        invoice_year = invoice_date.year
        invoice_month = invoice_date.month
        invoice_day = invoice_date.day
        invoice_day_of_week = invoice_date.weekday()

        # 2. Calculate payment-term features
        payment_term_days = (
            due_in_date - baseline_create_date
        ).days

        posting_to_due_days = (
            due_in_date - invoice_date
        ).days

        is_due_date_anomaly = int(
            posting_to_due_days < 0
        )

        # 3. Validate invoice amount and dates
        if total_open_amount <= 0:
            st.error(
                "Invoice amount must be greater than 0."
            )

        elif payment_term_days < 0:
            st.error(
                "Due date cannot be earlier than baseline creation date."
            )

        
        else:

            # 4. Retrieve customer history
            customer_history = get_customer_history(
                customer_id,
                invoice_date
            )

            # 5. Prepare model input
            payload = {
                "business_code": business_code,
                "invoice_currency": invoice_currency,
                "document_type": document_type,
                "cust_payment_terms": payment_terms,
                "total_open_amount": total_open_amount,

                "invoice_year": invoice_year,
                "invoice_month": invoice_month,
                "invoice_day": invoice_day,
                "invoice_day_of_week": invoice_day_of_week,

                "payment_term_days": payment_term_days,
                "posting_to_due_days": posting_to_due_days,
                "is_due_date_anomaly": is_due_date_anomaly,

                "has_customer_payment_history":
                    customer_history[
                        "has_customer_payment_history"
                    ],

                "customer_previous_invoice_count":
                    customer_history[
                        "customer_previous_invoice_count"
                    ],

                "customer_previous_cleared_count":
                    customer_history[
                        "customer_previous_cleared_count"
                    ],

                "customer_previous_late_rate":
                    customer_history[
                        "customer_previous_late_rate"
                    ],

                "customer_previous_avg_delay":
                    customer_history[
                        "customer_previous_avg_delay"
                    ],

                "customer_previous_median_delay":
                    customer_history[
                        "customer_previous_median_delay"
                    ],
            }

            # 6. Call prediction API
            try:
                response = requests.post(
                    f"{API_URL}/predict/invoice-risk",
                    json=payload,
                    timeout=30
                )

                if response.status_code == 200:

                    result = response.json()

                    probability = result[
                        "late_payment_probability"
                    ]

                    expected_delay = result[
                        "expected_delay_days"
                    ]

                    risk = result["invoice_risk"]

                    st.success(
                        "Invoice prediction completed successfully!"
                    )

                    st.divider()

                    # 7. Prediction results
                    st.subheader("📈 Invoice Risk Results")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Late Payment Probability",
                        f"{probability * 100:.2f}%"
                    )

                    col2.metric(
                        "Expected Payment Delay",
                        f"{expected_delay:.2f} days"
                    )

                    col3.metric(
                        "Invoice Risk",
                        risk
                    )

                    # Probability progress bar
                    st.markdown("### Late Payment Probability")

                    st.progress(
                        max(0.0, min(1.0, float(probability)))
                    )

                    st.caption(
                        f"{probability * 100:.2f}% estimated probability "
                        "of late payment."
                    )

                    # Risk-level indicator
                    st.markdown("### Risk Assessment")

                    if risk == "HIGH":
                        st.error(
                            "HIGH RISK: This invoice has a high "
                            "estimated probability of late payment."
                        )

                    elif risk == "MEDIUM":
                        st.warning(
                            "MEDIUM RISK: Monitor this invoice "
                            "for possible payment delay."
                        )

                    else:
                        st.success(
                            "LOW RISK: This invoice has a relatively "
                            "low estimated probability of late payment."
                        )

                    # Expected delay interpretation
                    if expected_delay > 0:
                        st.info(
                            f"Estimated payment delay: "
                            f"{expected_delay:.2f} days."
                        )
                    else:
                        st.info(
                            "The model estimates no positive payment delay."
                        )

                    st.divider()

                    # 8. Customer payment history
                    st.subheader("🕘 Customer Payment History")

                    previous_invoices = customer_history[
                        "customer_previous_invoice_count"
                    ]

                    previous_cleared = customer_history[
                        "customer_previous_cleared_count"
                    ]

                    if previous_cleared == 0:
                        st.warning(
                            "Limited payment history: This customer "
                            "has no previously cleared invoices before "
                            "the selected invoice date. The model may "
                            "have less historical information."
                        )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Previous Invoices",
                        previous_invoices
                    )

                    col2.metric(
                        "Previous Cleared Invoices",
                        previous_cleared
                    )

                    col1.metric(
                        "Previous Late Payment Rate",
                        (
                            f"{customer_history['customer_previous_late_rate'] * 100:.2f}%"
                            if customer_history[
                                "customer_previous_late_rate"
                            ] is not None
                            else "N/A"
                        )
                    )

                    col2.metric(
                        "Average Previous Delay",
                        (
                            f"{customer_history['customer_previous_avg_delay']:.2f} days"
                            if customer_history[
                                "customer_previous_avg_delay"
                            ] is not None
                            else "N/A"
                        )
                    )

                    median_delay = customer_history[
                        "customer_previous_median_delay"
                    ]

                    st.metric(
                        "Median Previous Delay",
                        (
                            f"{median_delay:.2f} days"
                            if median_delay is not None
                            else "N/A"
                        )
                    )

                    st.caption(
                        "Customer history is calculated using records "
                        "available before the selected invoice date."
                    )

                else:
                    st.error(
                        f"API Error ({response.status_code}): "
                        f"{response.text}"
                    )

            except requests.RequestException as error:
                st.error(
                    f"Could not connect to the prediction API: {error}"
                )


elif page == "Customer Risk":

    st.subheader("👥 Customer Payment Risk")

    st.write(
        "Analyse customer payment behaviour, outstanding exposure "
        "and predicted late-payment risk."
    )

    # 1. Fetch customer risk data from FastAPI
    try:
        response = requests.get(
            f"{API_URL}/customers/risk",
            timeout=30
        )

        if response.status_code == 200:

            data = response.json()

            total_customers = data.get("total_customers", 0)
            customers = data.get("customers", [])

            if not customers:
                st.warning("No customer risk records available.")

            else:

                # 2. Calculate risk category counts
                high_count = sum(
                    1 for c in customers
                    if c.get("customer_risk_category") == "HIGH"
                )

                medium_count = sum(
                    1 for c in customers
                    if c.get("customer_risk_category") == "MEDIUM"
                )

                low_count = sum(
                    1 for c in customers
                    if c.get("customer_risk_category") == "LOW"
                )

                total_exposure = sum(
                    c.get("outstanding_amount", 0) or 0
                    for c in customers
                )

                # 3. Display overall KPIs
                st.markdown("### 🎯 Customer Risk Overview")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Customers",
                    total_customers
                )

                col2.metric(
                    "High Risk",
                    high_count
                )

                col3.metric(
                    "Medium Risk",
                    medium_count
                )

                col4.metric(
                    "Low Risk",
                    low_count
                )

                st.metric(
                    "Total Outstanding Exposure",
                    f"{total_exposure:,.2f}"
                )

                st.divider()

                # 4. Risk distribution
                st.markdown("### 📊 Risk Distribution")

                risk_distribution = {
                    "HIGH": high_count,
                    "MEDIUM": medium_count,
                    "LOW": low_count
                }

                st.bar_chart(risk_distribution)

                st.divider()

                # 5. Customer search and filtering
                st.markdown("### 🔎 Customer Risk Details")

                col1, col2 = st.columns(2)

                with col1:
                    search_customer = st.text_input(
                        "Search Customer ID or Name",
                        placeholder="Enter customer ID or name"
                    )

                with col2:
                    selected_risk = st.selectbox(
                        "Filter by Risk Category",
                        ["ALL", "HIGH", "MEDIUM", "LOW"]
                    )

                filtered_customers = customers.copy()

                if selected_risk != "ALL":
                    filtered_customers = [
                        c for c in filtered_customers
                        if c.get("customer_risk_category")
                        == selected_risk
                    ]

                if search_customer.strip():
                    search_text = search_customer.strip().lower()

                    filtered_customers = [
                        c for c in filtered_customers
                        if search_text in str(
                            c.get("cust_number", "")
                        ).lower()
                        or search_text in str(
                            c.get("customer_name", "")
                        ).lower()
                    ]

                # Highest risk customers first
                filtered_customers = sorted(
                    filtered_customers,
                    key=lambda c: c.get(
                        "customer_risk_score", 0
                    ),
                    reverse=True
                )

                st.write(
                    f"Customers displayed: {len(filtered_customers)}"
                )

                # 6. Display customer table
                table_data = []

                for customer in filtered_customers:

                    table_data.append({
                        "Customer ID": customer.get("cust_number"),
                        "Customer Name": customer.get("customer_name"),
                        "Risk Score": customer.get(
                            "customer_risk_score"
                        ),
                        "Risk Category": customer.get(
                            "customer_risk_category"
                        ),
                        "Open Invoices": customer.get(
                            "open_invoice_count"
                        ),
                        "Outstanding Amount": customer.get(
                            "outstanding_amount"
                        ),
                        "Late Probability (%)": (
                            customer.get(
                                "average_late_probability", 0
                            ) * 100
                        ),
                        "Expected Delay (Days)": customer.get(
                            "average_expected_delay"
                        ),
                        "History Confidence": customer.get(
                            "history_confidence"
                        )
                    })

                st.dataframe(
                    table_data,
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                # 7. Individual customer details
                st.markdown("### 👤 Individual Customer Analysis")

                if filtered_customers:

                    customer_ids = [
                        c.get("cust_number")
                        for c in filtered_customers
                    ]

                    selected_customer_id = st.selectbox(
                        "Select Customer for Detailed Analysis",
                        customer_ids
                    )

                    selected_customer = next(
                        c for c in filtered_customers
                        if c.get("cust_number")
                        == selected_customer_id
                    )

                    st.markdown(
                        f"**Customer ID:** "
                        f"{selected_customer.get('cust_number')}"
                    )

                    st.markdown(
                        f"**Customer Name:** "
                        f"{selected_customer.get('customer_name')}"
                    )

                    risk_category = selected_customer.get(
                        "customer_risk_category"
                    )

                    risk_score = selected_customer.get(
                        "customer_risk_score", 0
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Customer Risk Score",
                        f"{risk_score:.2f}/100"
                    )

                    col2.metric(
                        "Risk Category",
                        risk_category
                    )

                    col3.metric(
                        "Open Invoices",
                        selected_customer.get(
                            "open_invoice_count", 0
                        )
                    )

                    if risk_category == "HIGH":
                        st.error("HIGH RISK CUSTOMER")

                    elif risk_category == "MEDIUM":
                        st.warning("MEDIUM RISK CUSTOMER")

                    else:
                        st.success("LOW RISK CUSTOMER")

                    st.markdown("#### Payment and Exposure Information")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Outstanding Amount",
                        f"{selected_customer.get('outstanding_amount', 0):,.2f}"
                    )

                    col2.metric(
                        "Average Late Payment Probability",
                        f"{selected_customer.get('average_late_probability', 0) * 100:.2f}%"
                    )

                    col1.metric(
                        "Average Expected Delay",
                        f"{selected_customer.get('average_expected_delay', 0):.2f} days"
                    )

                    col2.metric(
                        "Historical Late Payment Rate",
                        f"{selected_customer.get('historical_late_rate', 0) * 100:.2f}%"
                    )

                    st.markdown("#### Historical Payment Information")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Previous Invoices",
                        selected_customer.get(
                            "previous_invoice_count", 0
                        )
                    )

                    col2.metric(
                        "Historical Average Delay",
                        f"{selected_customer.get('historical_avg_delay', 0):.2f} days"
                    )

                    st.write(
                        "History Confidence:",
                        selected_customer.get(
                            "history_confidence", "UNKNOWN"
                        )
                    )

                    st.write(
                        "Invoice Currency:",
                        selected_customer.get(
                            "invoice_currency", "N/A"
                        )
                    )

                else:
                    st.info(
                        "No customers match the selected filters."
                    )

        else:
            st.error(
                f"Customer Risk API Error "
                f"({response.status_code}): {response.text}"
            )

    except requests.RequestException as error:
        st.error(
            f"Could not connect to Customer Risk API: {error}"
        )


elif page == "Cash Flow Forecast":

    import pandas as pd

    st.subheader("💹 Cash Flow Forecast")

    st.caption(
        "Historical collection estimates based on the invoice dataset. "
        "These are not current 2026 financial forecasts."
    )

    try:
        # 1. Fetch forecast data from FastAPI
        with st.spinner("Loading cash-flow forecast from API..."):
            response = requests.get(
                f"{API_URL}/cashflow",
                timeout=30
            )

        if response.status_code != 200:
            st.error(
                f"Cash Flow API Error ({response.status_code}): "
                f"{response.text}"
            )

        else:
            payload = response.json()

            forecast_records = payload.get("forecast", [])
            kpi_records = payload.get("kpis", [])

            # 2. Handle empty API results
            if not isinstance(forecast_records, list) or not forecast_records:
                st.warning("No cash-flow forecast records are available.")

            else:
                forecast_df = pd.DataFrame(forecast_records)

                required_columns = {
                    "currency",
                    "horizon_days",
                    "scenario",
                    "outstanding_amount",
                    "estimated_collection_amount",
                    "estimated_collection_invoice_count"
                }

                missing_columns = required_columns - set(forecast_df.columns)

                if missing_columns:
                    st.error(
                        "The Cash Flow API response is missing required "
                        f"fields: {', '.join(sorted(missing_columns))}"
                    )

                else:
                    # 3. Currency selector
                    currencies = sorted(
                        forecast_df["currency"].dropna().unique().tolist()
                    )

                    if not currencies:
                        st.warning("No valid currency records were returned.")

                    else:
                        selected_currency = st.selectbox(
                            "Select Invoice Currency",
                            currencies,
                            key="cashflow_currency"
                        )

                        currency_forecast = forecast_df[
                            forecast_df["currency"] == selected_currency
                        ].copy()

                        # 4. Get matching KPI record
                        if isinstance(kpi_records, list):
                            currency_kpi = next(
                                (
                                    item for item in kpi_records
                                    if item.get("currency") == selected_currency
                                ),
                                None
                            )
                        else:
                            currency_kpi = None

                        # 5. Display KPI cards
                        st.markdown("### 💰 Cash Flow Overview")

                        if currency_kpi:
                            col1, col2, col3, col4 = st.columns(4)

                            col1.metric(
                                "Open Invoices",
                                f"{int(currency_kpi.get('open_invoice_count', 0)):,}"
                            )

                            col2.metric(
                                "Outstanding Amount",
                                f"{selected_currency} "
                                f"{currency_kpi.get('outstanding_amount', 0):,.2f}"
                            )

                            col3.metric(
                                "Expected 30-Day Collections",
                                f"{selected_currency} "
                                f"{currency_kpi.get('expected_30_day_collections', 0):,.2f}"
                            )

                            col4.metric(
                                "Expected 90-Day Collections",
                                f"{selected_currency} "
                                f"{currency_kpi.get('expected_90_day_collections', 0):,.2f}"
                            )

                            st.caption(
                                "High-risk customers: "
                                f"{int(currency_kpi.get('high_risk_customer_count', 0)):,}"
                            )
                        else:
                            st.warning(
                                "KPI data is unavailable for the selected currency."
                            )

                        # 6. Forecast scenario comparison
                        st.markdown("### 📉 Collection Scenario Comparison")

                        chart_data = currency_forecast.pivot_table(
                            index="horizon_days",
                            columns="scenario",
                            values="estimated_collection_amount",
                            aggfunc="mean"
                        ).sort_index()

                        scenario_order = [
                            scenario for scenario in
                            ["worst", "expected", "best"]
                            if scenario in chart_data.columns
                        ]

                        chart_data = chart_data[scenario_order]

                        st.line_chart(
                            chart_data,
                            use_container_width=True
                        )

                        st.caption(
                            "The chart compares estimated collections "
                            "under worst, expected and best scenarios."
                        )

                        # 7. Complete forecast table
                        st.markdown("### 📋 Detailed Forecast")

                        display_df = currency_forecast[
                            [
                                "horizon_days",
                                "scenario",
                                "outstanding_amount",
                                "estimated_collection_amount",
                                "estimated_collection_invoice_count"
                            ]
                        ].copy()

                        display_df = display_df.sort_values(
                            by=["horizon_days", "scenario"]
                        )

                        display_df["outstanding_amount"] = (
                            display_df["outstanding_amount"]
                            .map(lambda value: f"{selected_currency} {value:,.2f}")
                        )

                        display_df["estimated_collection_amount"] = (
                            display_df["estimated_collection_amount"]
                            .map(lambda value: f"{selected_currency} {value:,.2f}")
                        )

                        display_df["estimated_collection_invoice_count"] = (
                            display_df["estimated_collection_invoice_count"]
                            .map(lambda value: f"{value:,.1f}")
                        )

                        display_df = display_df.rename(
                            columns={
                                "horizon_days": "Forecast Horizon (Days)",
                                "scenario": "Scenario",
                                "outstanding_amount": "Outstanding Amount",
                                "estimated_collection_amount": "Estimated Collections",
                                "estimated_collection_invoice_count":
                                    "Estimated Invoice Count"
                            }
                        )

                        st.dataframe(
                            display_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.caption(
                            "All displayed forecast figures are retrieved "
                            "from the connected FastAPI /cashflow endpoint."
                        )

    except requests.RequestException as error:
        st.error(
            f"Could not connect to Cash Flow API: {error}"
        )

    except (ValueError, TypeError) as error:
        st.error(
            f"Could not process the Cash Flow API response: {error}"
        )



elif page == "Explainable AI":

    import pandas as pd

    st.subheader("🧠 Explainable AI")
    st.write(
        "Understand why the model predicts a particular invoice "
        "as high or low risk using SHAP explanations."
    )

    st.caption(
        "Explanations are retrieved from the connected FastAPI service."
    )

    invoice_id = st.text_input(
        "Enter Invoice ID",
        value="2960623488",
        key="explain_invoice_id"
    )

    if st.button("Explain Invoice", use_container_width=True):

        if not invoice_id.strip():
            st.warning("Please enter a valid Invoice ID.")

        elif not invoice_id.strip().isdigit():
            st.warning("Invoice ID must contain digits only.")

        else:
            try:
                with st.spinner("Generating invoice explanation..."):

                    response = requests.get(
                        f"{API_URL}/explain/{invoice_id.strip()}",
                        timeout=30
                    )

                if response.status_code == 404:
                    st.warning(
                        "No explanation found for this Invoice ID. "
                        "Please check the ID and try again."
                    )

                elif response.status_code != 200:
                    st.error(
                        f"Explanation API Error ({response.status_code}): "
                        f"{response.text}"
                    )

                else:
                    data = response.json()

                    if not data:
                        st.warning(
                            "The API returned an empty explanation."
                        )

                    elif not isinstance(data.get("top_reasons"), list):
                        st.error(
                            "The API response does not contain valid "
                            "SHAP explanation records."
                        )

                    elif not data["top_reasons"]:
                        st.warning(
                            "No SHAP feature explanations are available."
                        )

                    else:
                        # 1. Prediction overview
                        st.markdown("### Prediction Overview")

                        col1, col2 = st.columns(2)

                        baseline = float(
                            data["baseline_probability"]
                        ) * 100

                        predicted = float(
                            data["predicted_probability"]
                        ) * 100

                        col1.metric(
                            "Baseline Probability",
                            f"{baseline:.2f}%"
                        )

                        col2.metric(
                            "Predicted Late Payment Probability",
                            f"{predicted:.2f}%",
                            delta=f"{predicted - baseline:+.2f} percentage points"
                        )

                        # 2. Probability comparison
                        st.markdown("### Model Probability Comparison")

                        probability_df = pd.DataFrame({
                            "Probability": [
                                baseline,
                                predicted
                            ]
                        }, index=[
                            "Baseline",
                            "Predicted"
                        ])

                        st.bar_chart(probability_df)

                        # 3. SHAP feature contributions
                        st.markdown("### Top 5 SHAP Reasons")

                        reasons = data["top_reasons"]

                        shap_df = pd.DataFrame(reasons)

                        required = {
                            "feature",
                            "value",
                            "reason",
                            "shap_value",
                            "direction"
                        }

                        missing = required - set(shap_df.columns)

                        if missing:
                            st.error(
                                "Missing SHAP fields: "
                                + ", ".join(sorted(missing))
                            )

                        else:
                            shap_df["shap_value"] = pd.to_numeric(
                                shap_df["shap_value"],
                                errors="coerce"
                            )

                            if shap_df["shap_value"].isna().any():
                                st.error(
                                    "Some SHAP contribution values are invalid."
                                )

                            else:
                                chart_df = shap_df.set_index(
                                    "feature"
                                )[["shap_value"]]

                                st.bar_chart(chart_df)

                                st.caption(
                                    "Positive SHAP contributions increase "
                                    "predicted risk; negative contributions "
                                    "decrease predicted risk."
                                )

                                # 4. Plain-language explanations
                                st.markdown(
                                    "### Why Did the Model Make This Prediction?"
                                )

                                for index, item in enumerate(reasons, start=1):

                                    direction = item.get(
                                        "direction",
                                        "Not specified"
                                    )

                                    st.markdown(
                                        f"**{index}. {item['feature']}**"
                                    )

                                    st.write(item["reason"])

                                    st.caption(
                                        f"Feature value: {item['value']} | "
                                        f"SHAP contribution: "
                                        f"{float(item['shap_value']):+.6f} | "
                                        f"{direction}"
                                    )

                                    st.divider()

                        st.caption(
                            f"Invoice ID: {data['invoice_id']} | "
                            "Explanation supplied by FastAPI /explain endpoint."
                        )

            except requests.RequestException as error:
                st.error(
                    f"Could not connect to Explainable AI API: {error}"
                )

            except (ValueError, TypeError, KeyError) as error:
                st.error(
                    f"Could not process the explanation response: {error}"
                )
