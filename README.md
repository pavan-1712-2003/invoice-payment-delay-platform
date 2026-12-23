# InvoiceIQ – Invoice Payment Delay & Cash-Flow Intelligence Platform

**Project:** Orvians Technologies – 8-Week AI/ML Internship  
**Project status:** Weeks 1–7 completed. Week 8 dashboard implementation and primary functional checks completed; final repository review and submission deliverables remain.

## 1. Project Overview

InvoiceIQ is an AI/ML platform for analysing invoice payment behaviour. It predicts late-payment probability, estimates payment delay, assesses customer payment risk, forecasts historical cash collections, and explains model predictions using SHAP.

The application contains five Streamlit sections:

1. **Dashboard** – platform status, customer-risk distribution, currency-wise exposure and collection KPIs.
2. **Invoice Risk** – late-payment probability, expected delay and customer payment history.
3. **Customer Risk** – customer-level risk scores, search, filtering and exposure details.
4. **Cash Flow Forecast** – CAD/USD collection scenarios for 30, 60 and 90 days.
5. **Explainable AI** – baseline and predicted probabilities with SHAP-based explanations.

The Streamlit frontend communicates with a FastAPI backend, which serves model predictions and precomputed analytical results.

> **Historical-data limitation:** The selected dataset covers 2018–2020 and ends on 22 May 2020. Forecasts and dashboard figures are historical analytical estimates, not current 2026 financial forecasts or live business cash-flow projections.

## 2. Dataset

- **Dataset:** Customer Invoices Dataset – Payment Date Prediction on Open Invoices
- **Source:** Kaggle – `pradumn203/payment-date-prediction-for-invoices-dataset`
- **Raw data:** 50,000 rows × 19 columns
- **After duplicate removal:** 48,839 rows
- **Processed data:** 48,839 rows × 34 columns
- Open invoices with missing clear dates are retained for prediction.

### Preprocessing and feature engineering

- Standardised column names and data types.
- Handled missing values and removed duplicate records.
- Created the late-payment target for invoices with known payment dates.
- Generated invoice date, payment-term and due-date features.
- Created historical customer behaviour features.
- Used chronological splitting and only information available before the invoice date to prevent target leakage.

## 3. Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy, PyArrow |
| Machine learning | Scikit-learn, Random Forest, Gradient Boosting, XGBoost |
| Explainability | SHAP |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Visualisation | Matplotlib, Streamlit charts |
| Testing | Pytest |
| Model persistence | Joblib |

## 4. System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]
    B --> C[Dashboard]
    B --> D[Invoice Risk]
    B --> E[Customer Risk]
    B --> F[Cash Flow Forecast]
    B --> G[Explainable AI]
    C --> H[FastAPI Backend]
    D --> H
    E --> H
    F --> H
    G --> H
    H --> I[Invoice Classification Model]
    H --> J[Payment Delay Regression Model]
    H --> K[Customer History and Risk Data]
    H --> L[Cash Flow Forecast Data]
    H --> M[SHAP Explanations]
    I --> N[Prediction and Analytics Responses]
    J --> N
    K --> N
    L --> N
    M --> N
    N --> B
```

## 5. Project Structure

The main project directories are organised as follows. Some generated reports and model files are intentionally not listed individually.

```text
InvoiceIQ/
├── datasets/
│   ├── raw/
│   └── processed/
├── docs/
├── frontend/
│   ├── app.py
│   └── customer_history.py
├── logs/
├── models/
├── notebooks/
├── reports/
│   ├── week6/
│   └── week7/
├── scripts/
├── src/
│   ├── analytics/
│   └── api/
│       ├── main.py
│       ├── schemas.py
│       ├── services.py
│       ├── invoice_service.py
│       ├── customer_service.py
│       └── cashflow_service.py
├── tests/
│   └── test_api.py
├── week5_submission/
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Week-wise Implementation

### Week 1 – Data Cleaning and Preprocessing

- Inspected the raw invoice dataset.
- Identified missing values and duplicate records.
- Standardised column names and data types.
- Created the late-payment target.
- Generated data dictionary and cleaning reports.

### Week 2 – Exploratory Data Analysis

- Analysed invoice payment behaviour and payment delays.
- Created visualisations and business insights.
- Examined invoice ageing categories, correlations and customer trends.

### Week 3 – Feature Engineering

- Created invoice date and payment-term features.
- Generated historical customer behaviour features.
- Implemented chronological train/test splitting.
- Prevented data leakage by using only previously available customer records.

### Week 4 – Late-Payment Classification

- Compared Logistic Regression, Random Forest and XGBoost configurations.
- Evaluated precision, recall, F1-score, ROC-AUC and PR-AUC.
- Examined class imbalance, decision thresholds and probability calibration.
- Selected a calibrated classification model for the prediction pipeline.

**Final calibrated classification model – held-out test results**

| Metric | Result |
|---|---:|
| Accuracy | 0.7609 |
| Precision | 0.6753 |
| Recall | 0.7767 |
| F1-score | 0.7224 |
| ROC-AUC | 0.8389 |
| PR-AUC | 0.8052 |
| Brier score | 0.155073 |
| Log loss | 0.477883 |

These are historical test-split metrics. They do not guarantee performance on newer data or individual invoices.

### Week 5 – Payment Delay Regression

- Developed a Gradient Boosting regression model.
- Predicted expected payment delay in days.
- Evaluated MAE, RMSE and R².
- Applied a 48-day prediction cap.

| Metric | Result |
|---|---:|
| MAE | 1.872 days |
| RMSE | 4.452 days |
| R² | 0.608 |

### Week 6 – Customer Risk and Cash-Flow Forecasting

- Generated invoice-level predictions and customer-level risk scores.
- Categorised customers as LOW, MEDIUM or HIGH risk.
- Generated 30-day, 60-day and 90-day collection scenarios.
- Created worst-case, expected and best-case forecasts.
- Performed historical forecast backtesting.

Risk categories:

- **LOW:** probability below 0.30
- **MEDIUM:** probability from 0.30 to below 0.60
- **HIGH:** probability of 0.60 or above

Historical forecast backtesting:

- Forecast MAE: 5.768 days
- Baseline MAE: 8.166 days

### Week 7 – Explainable AI and FastAPI

Implemented SHAP-based explanations and REST API endpoints.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | API health check |
| POST | `/predict/invoice-risk` | Predict invoice risk and expected delay |
| GET | `/customers/risk` | Retrieve customer risk scores |
| GET | `/cashflow` | Retrieve cash-flow forecasts and KPIs |
| GET | `/invoice/{invoice_id}` | Retrieve stored invoice prediction |
| GET | `/explain/{invoice_id}` | Retrieve SHAP explanation |

API test result: **7 passed**, with one non-fatal deprecation warning.

### Week 8 – Streamlit Dashboard and Integration

Implemented a five-section Streamlit application connected to FastAPI.

#### Dashboard

- Displays platform, model, frontend and API status.
- Shows customer-risk distribution and currency-wise cash-flow KPIs.
- Communicates backend unavailability and historical data limitations.

#### Invoice Risk

- Accepts invoice and customer information.
- Calculates date-based features and retrieves customer history.
- Sends prediction requests to FastAPI.
- Displays late-payment probability, expected delay and risk category.
- Validates invalid invoice amounts and handles API errors.

#### Customer Risk

- Retrieves customer risk scores from FastAPI.
- Supports customer search and risk-category filtering.
- Displays customer-level risk, outstanding exposure and payment history.
- Handles empty search results.

#### Cash Flow Forecast

- Retrieves forecast data from FastAPI.
- Supports CAD and USD selection.
- Displays outstanding exposure and forecast KPIs.
- Compares worst-case, expected and best-case scenarios.
- Displays the detailed forecast table.

#### Explainable AI

- Accepts an invoice ID and retrieves SHAP explanations from FastAPI.
- Displays baseline and predicted probabilities.
- Displays top contributing features and plain-language explanations.
- Handles invalid, empty and unknown invoice IDs.

#### Integration and validation completed

- Verified FastAPI and Streamlit communication.
- Tested dashboard recovery after backend restart.
- Tested invoice prediction using invoice details from the raw dataset.
- Tested customer-risk summary and individual customer details.
- Checked CAD and USD cash-flow KPI values.
- Verified cash-flow chart and detailed table visibility.
- Verified SHAP explanation output.
- Tested zero invoice amount validation.
- Tested invalid and empty invoice IDs.
- Tested date-anomaly handling, including negative `posting_to_due_days`.
- Re-ran the API test suite: 7 passed, one non-fatal deprecation warning.

**Week 8 status:** The five dashboard sections and their primary integration flows have been tested. Final repository verification, any remaining edge-case checks, presentation, demo and resume summary remain before final submission.

## 7. Installation and Setup

### Step 1 – Clone the repository

```powershell
git clone https://github.com/pavan-1712-2003/invoice-payment-delay-platform.git
cd invoice-payment-delay-platform
```

### Step 2 – Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3 – Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Ensure the required dataset and model files are available in their expected project directories. Large files excluded from Git must be obtained separately. The application will not run fully if required model or dataset artefacts are missing.

## 8. Running the Application

Run the backend and frontend in two separate PowerShell terminals from the project root.

### Terminal 1 – FastAPI backend

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

- API documentation: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### Terminal 2 – Streamlit frontend

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend\app.py
```

- Dashboard: `http://localhost:8501`

Keep both terminals running while using the application.

> If PowerShell blocks virtual-environment activation, use the Python executable directly: `.\.venv\Scripts\python.exe -m streamlit run frontend\app.py` and `.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`.

## 9. Testing

Run the API test suite from the project root:

```powershell
python -m pytest tests\test_api.py -v
```

Compile the main application files:

```powershell
python -m py_compile frontend\app.py src\api\main.py src\api\schemas.py src\api\services.py
```

The recorded API test result is 7 passed, with one non-fatal deprecation warning. Manual Streamlit checks are documented above; they are not a substitute for automated end-to-end tests.

## 10. Limitations

- The dataset contains historical records ending on 22 May 2020.
- Model performance may change on newer invoice data.
- A probability is an estimate, not a guarantee of an individual invoice outcome.
- Predictions depend on the quality and availability of invoice information.
- Customers with limited historical payment records may have lower history confidence.
- Cash-flow forecasts depend on historical invoice information and model assumptions.
- SHAP explanations describe model contributions; they do not establish causation.
- Additional production testing, monitoring, authentication and deployment configuration are required before real business use.

## 11. Future Improvements

- Validate models using newer invoice datasets.
- Add scheduled model retraining and model-drift monitoring.
- Improve production logging, monitoring and error reporting.
- Add authentication and role-based access control.
- Deploy the application to a cloud platform.
- Evaluate forecasts on additional time periods.
- Add automated end-to-end tests.

## 12. Final Submission Checklist

- [x] Five-section Streamlit dashboard implemented.
- [x] FastAPI integration for the main dashboard workflows.
- [x] Main dashboard and prediction flows manually tested.
- [x] API test suite: 7 passing tests.
- [ ] Final repository and GitHub reproducibility review.
- [ ] Verify architecture diagram and all required artefacts are present in the repository.
- [ ] Prepare a 10–12 slide project presentation.
- [ ] Prepare a 10-minute live or recorded demonstration.
- [ ] Prepare a concise resume-ready project summary.

**Final project status:** Weeks 1–7 completed. Week 8 application implementation and primary functional validation completed; final submission deliverables remain.
