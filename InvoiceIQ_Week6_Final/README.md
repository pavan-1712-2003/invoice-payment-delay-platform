# InvoiceIQ – Week 7 Submission
## Explainable AI (SHAP) + FastAPI

### 1. Project Overview

InvoiceIQ is an AI/ML-based Invoice Payment Delay and Cash-Flow Intelligence Platform.

The project aims to predict invoice payment delays, estimate expected settlement times, identify high-risk invoices and customers, and forecast future cash collections.

**Week 7 focuses on:**
- Explaining late-payment predictions using SHAP.
- Building a REST API using FastAPI.
- Providing invoice-level and customer-level risk information.
- Exposing cash-flow forecasts.
- Validating API requests and responses.
- Testing API functionality using pytest.

### 2. Dataset

**Dataset:** Customer Invoices Dataset

The project uses processed invoice data and previously trained machine learning models.

### 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- SHAP
- FastAPI
- Pydantic
- Uvicorn
- Pytest
- Joblib
- Matplotlib

### 4. Project Structure

```text
InvoiceIQ_Week6_Final/
│
├── datasets/
│
├── models/
│
├── reports/
│   ├── week6/
│   └── week7/
│
├── src/
│   ├── analytics/
│   │   ├── explain_global.py
│   │   ├── explain_invoice.py
│   │   ├── shap_service.py
│   │   ├── invoice_risk_scoring.py
│   │   ├── customer_risk_scoring.py
│   │   └── cashflow_forecasting.py
│   │
│   └── api/
│       ├── main.py
│       ├── schemas.py
│       ├── services.py
│       ├── invoice_service.py
│       └── customer_service.py
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
└── README.md
```

### 5. Installation

Open PowerShell and navigate to the project directory:

```powershell
cd C:\invioce_data\InvoiceIQ_Week6_Final
```

Install the required dependencies:

```powershell
C:\invioce_data\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 6. Running the FastAPI Application

Run the following command from the project root:

```powershell
C:\invioce_data\.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Swagger UI documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Root endpoint |
| GET | `/health` | API health check |
| POST | `/predict/invoice-risk` | Predict invoice late-payment risk |
| GET | `/invoice/{invoice_id}` | Retrieve invoice prediction details |
| GET | `/customers/risk` | Retrieve customer risk information |
| GET | `/cashflow` | Retrieve cash-flow forecasts and KPIs |
| GET | `/explain/{invoice_id}` | Retrieve SHAP-based invoice explanation |

### 8. Sample API Requests and Responses

#### A. Health Check

**Request:**

```http
GET /health
```

**Response:**

```json
{
  "status": "healthy",
  "project": "InvoiceIQ"
}
```

#### B. Invoice Risk Prediction

**Request:**

```http
POST /predict/invoice-risk
```

**Sample JSON:**

```json
{
  "business_code": "U001",
  "invoice_currency": "USD",
  "document_type": "RV",
  "cust_payment_terms": "N30",
  "total_open_amount": 1500,
  "invoice_year": 2020,
  "invoice_month": 2,
  "invoice_day": 15,
  "invoice_day_of_week": 5,
  "payment_term_days": 30,
  "posting_to_due_days": 30,
  "is_due_date_anomaly": 0,
  "has_customer_payment_history": 1,
  "customer_previous_invoice_count": 10,
  "customer_previous_cleared_count": 8,
  "customer_previous_late_rate": 0.2,
  "customer_previous_avg_delay": 3,
  "customer_previous_median_delay": 2
}
```

**Verified response:**

```json
{
  "late_payment_probability": 0.5829,
  "expected_delay_days": 1.13,
  "invoice_risk": "MEDIUM"
}
```

#### C. Invoice Details

**Request:**

```http
GET /invoice/2960623488
```

Returns the stored invoice prediction record.

Unknown invoice IDs return HTTP 404.

#### D. Customer Risk

**Request:**

```http
GET /customers/risk
```

Returns customer-level risk information, including outstanding amounts, historical payment behaviour, risk scores and risk categories.

#### E. Cash-Flow Forecast

**Request:**

```http
GET /cashflow
```

Returns:
- 30-day, 60-day and 90-day collection forecasts.
- Best-case, expected and worst-case scenarios.
- Currency-level cash-flow KPIs.

#### F. SHAP Explanation

**Request:**

```http
GET /explain/2960623488
```

Returns the baseline probability, predicted probability and top SHAP-based reasons contributing to the invoice prediction.

### 9. Explainable AI Using SHAP

SHAP (SHapley Additive exPlanations) is used to interpret the late-payment classification model.

The explainability implementation includes:

- Global feature importance.
- SHAP summary plot.
- Invoice-level waterfall explanation.
- Invoice-level force plot.
- Plain-language explanations of important prediction drivers.

The explanations help identify factors associated with higher or lower late-payment risk.

SHAP values describe model contributions, not proof of causation.

### 10. API Validation and Error Handling

Pydantic schemas are used to validate incoming prediction requests and structure API responses.

Validation includes:
- Required input fields and data types.
- Valid calendar dates.
- Valid month and weekday ranges.
- Non-negative invoice amounts and payment-term values.
- Probability values between 0 and 1.
- Consistency between customer payment-history fields.

Unknown invoice IDs return HTTP 404.

### 11. Running Automated Tests

Run the test suite from the project root:

```powershell
C:\invioce_data\.venv\Scripts\python.exe -m pytest tests/test_api.py -v
```

**Verified test result:**

```text
7 passed, 1 warning
```

The tests cover:
- Health endpoint.
- Invoice details retrieval.
- Unknown invoice handling.
- Invoice explanation.
- Unknown explanation handling.
- Customer risk endpoint.
- Cash-flow endpoint.

### 12. Week 7 Deliverables

| Deliverable | Status |
|---|---|
| SHAP global and local explanation scripts | Implemented |
| SHAP visual explanation outputs | Generated |
| FastAPI application | Implemented |
| Pydantic request and response validation | Implemented |
| Required API endpoints | Implemented |
| Pytest API test suite | 7 tests passed |
| README documentation | This document |
| SHAP analysis notebook | Pending |
| Swagger UI screenshot | Pending |

### 13. Limitations

- Predictions are based on historical invoice data.
- The underlying dataset ends on 22 May 2020.
- Forecasts are historical analytical estimates, not live 2026 financial forecasts.
- SHAP explanations describe model behaviour and should not be interpreted as causal relationships.
- The invoice details endpoint retrieves stored predictions rather than retraining or rerunning the model for each request.

### 14. Conclusion

Week 7 integrates explainable machine learning with a FastAPI application.

The API provides access to invoice predictions, customer risk information, cash-flow forecasts and SHAP-based explanations. Pydantic validation and automated tests help improve reliability and maintainability.

This implementation provides the API foundation for the InvoiceIQ platform.