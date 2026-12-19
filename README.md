# InvoiceIQ – Invoice Payment Delay & Cash-Flow Intelligence Platform

An end-to-end AI/ML project that analyzes invoice payment behavior, predicts late payments, estimates settlement delays, evaluates customer payment risk, and forecasts future cash collections.

**Project Type:** AI/ML | Predictive Analytics | Explainable AI | Financial Intelligence  
**Development:** 8-Week AI/ML Internship Project  
**Current Progress:** Weeks 1–7 Completed  
**Status:** Week 8 – Final Product Integration Pending

---

## 1. Project Overview

InvoiceIQ is an intelligent invoice analytics platform designed to help businesses understand payment behavior and improve cash-flow planning.

Late invoice payments can create cash-flow problems, increase financial uncertainty, and make business planning difficult.

InvoiceIQ uses machine learning and data analytics to address these challenges through:

- Invoice payment delay prediction.
- Expected payment and settlement time estimation.
- Customer payment risk scoring.
- Cash collection forecasting for 30, 60, and 90 days.
- Explainable AI using SHAP.
- REST API integration using FastAPI.

The objective is to transform historical invoice data into actionable financial insights.

## 2. Project Objectives

1. Clean and preprocess historical invoice data.
2. Perform exploratory data analysis to identify payment trends.
3. Engineer meaningful features for machine learning.
4. Build classification models to predict late payments.
5. Develop regression models to estimate payment delays.
6. Generate customer-level payment risk scores.
7. Forecast expected cash collections.
8. Explain model predictions using SHAP.
9. Expose predictions and analytics through REST APIs.
10. Integrate the developed components into a final application.

## 3. Dataset

**Dataset:** Customer Invoices Dataset

**Source:** Kaggle  
https://www.kaggle.com/datasets/pradumn203/payment-date-prediction-for-invoices-dataset

The project uses this dataset consistently across the internship modules.

The dataset contains historical invoice information, including invoice dates, due dates, customer details, payment terms, outstanding amounts, and payment-related information.

Dataset preprocessing and feature engineering were performed before model development.

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | Gradient Boosting |
| Model Explainability | SHAP |
| API Development | FastAPI |
| Data Validation | Pydantic |
| API Testing | Pytest |
| Data Storage | CSV, Parquet |
| Model Storage | Joblib |
| Development Tools | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

## 5. Internship Progress – Week 1 to Week 7

### Week 1 – Data Cleaning and Preprocessing

**Main Deliverable:** Cleaned Dataset

Activities:
- Loaded and inspected the original invoice dataset.
- Analyzed data types and dataset structure.
- Identified missing values and duplicate records.
- Checked invalid and inconsistent values.
- Standardized date and categorical fields.
- Performed data quality validation.
- Created a data dictionary and cleaning documentation.
- Exported processed data into CSV and Parquet formats.

**Outcome:** A cleaned and structured dataset ready for further analysis.

### Week 2 – Exploratory Data Analysis (EDA)

**Main Deliverable:** Exploratory Data Analysis Report

Activities:
- Performed univariate and bivariate analysis.
- Analyzed invoice amounts and payment distributions.
- Examined customer payment behavior.
- Studied overdue invoices and payment patterns.
- Analyzed invoice aging and payment trends.
- Created visualizations to identify business patterns.
- Documented important business insights.

**Outcome:** Better understanding of invoice payment behavior and factors associated with payment delays.

### Week 3 – Feature Engineering

**Main Deliverable:** ML-Ready Dataset

Activities:
- Created date-based features.
- Extracted invoice year, month, day, and weekday.
- Engineered payment-term features.
- Developed customer historical payment behavior features.
- Created classification and regression targets.
- Used chronological data splitting.
- Identified and prevented target leakage.
- Documented engineered features.

**Outcome:** A structured machine learning dataset with relevant predictive features.

### Week 4 – Classification Models

**Main Deliverable:** Late Payment Prediction Model

Activities:
- Developed a baseline classification model.
- Trained and evaluated classification algorithms.
- Worked with class imbalance.
- Evaluated precision, recall, F1-score, ROC-AUC, and PR-AUC.
- Analyzed confusion matrices.
- Examined probability calibration.
- Selected an appropriate prediction threshold.

**Outcome:** A classification pipeline capable of estimating the probability of late invoice payment.

### Week 5 – Regression and Payment Date Prediction

**Main Deliverable:** Payment Delay Prediction Model

Activities:
- Developed regression models for payment delay estimation.
- Predicted expected settlement delays.
- Evaluated models using MAE, RMSE, and R².
- Analyzed prediction errors and residuals.
- Compared model performance.
- Developed invoice-level prediction outputs.
- Examined predicted versus actual payment delays.

**Outcome:** A regression pipeline for estimating invoice payment delays and expected settlement timing.

### Week 6 – Customer Risk Scoring and Cash-Flow Forecasting

**Main Deliverable:** Customer Risk Scores and Cash-Flow Forecasts

Activities:
- Developed customer-level payment risk scoring.
- Generated invoice-level risk predictions.
- Analyzed historical collection behavior.
- Forecasted expected cash collections.
- Generated 30-day, 60-day, and 90-day forecasts.
- Developed best-case, expected-case, and worst-case scenarios.
- Performed historical backtesting.
- Documented forecasting KPIs and model validation.

**Outcome:** Customer risk analytics and cash-flow forecasting outputs to support financial planning.

### Week 7 – Explainable AI and FastAPI Development

**Main Deliverable:** Explainable AI API

Activities:

**Explainable AI using SHAP**
- Implemented SHAP-based model explanations.
- Generated global feature importance.
- Created SHAP summary visualizations.
- Generated local invoice-level explanations.
- Created waterfall and force plots.
- Extracted important factors influencing individual predictions.
- Converted model explanations into understandable business reasons.

**FastAPI Development**

Implemented REST API endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API root |
| GET | `/health` | Health check |
| POST | `/predict/invoice-risk` | Predict invoice late-payment risk |
| GET | `/invoice/{invoice_id}` | Retrieve invoice prediction details |
| GET | `/customers/risk` | Retrieve customer risk scores |
| GET | `/cashflow` | Retrieve cash-flow forecasts |
| GET | `/explain/{invoice_id}` | Retrieve SHAP-based invoice explanation |

Additional implementation:
- Pydantic request and response validation.
- Input validation and error handling.
- Handling unknown invoice IDs.
- Automated API testing using Pytest.
- Swagger API documentation.
- Saved API screenshots and sample responses.

**Testing Result:**

- Total automated tests: 7
- Passed: 7
- Failed: 0

**Outcome:** A working FastAPI service providing invoice predictions, customer risk information, cash-flow forecasts, and explainable AI results.

---

## 6. Project Architecture

The development workflow follows this structure:

```text
Historical Invoice Dataset
          |
          v
Data Cleaning and Preprocessing
          |
          v
Exploratory Data Analysis
          |
          v
Feature Engineering
          |
          v
Machine Learning Models
          |
          +----------------------+
          |                      |
          v                      v
Late Payment Prediction    Payment Delay Prediction
          |                      |
          +----------+-----------+
                     |
                     v
           Customer Risk Scoring
                     |
                     v
           Cash-Flow Forecasting
                     |
                     v
             SHAP Explainability
                     |
                     v
                FastAPI
                     |
                     v
             Final Application
```

## 7. API Usage

### Start the API

From the Week 7 project directory:

```powershell
C:\invioce_data\.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload
```

### Open Swagger Documentation

http://127.0.0.1:8000/docs

### Health Check

```http
GET /health
```

Example response:

```json
{
  "status": "healthy",
  "project": "InvoiceIQ"
}
```

### Invoice Risk Prediction

```http
POST /predict/invoice-risk
```

Example response:

```json
{
  "late_payment_probability": 0.5829,
  "expected_delay_days": 1.13,
  "invoice_risk": "MEDIUM"
}
```

The prediction values above are an example from the tested API request.

## 8. Model Explainability

InvoiceIQ uses SHAP (SHapley Additive exPlanations) to interpret machine learning predictions.

SHAP helps identify:
- Features influencing overall model predictions.
- Factors increasing or decreasing late-payment probability.
- Important factors behind individual invoice predictions.
- Business-readable explanations for predicted risk.

The project includes global feature importance, SHAP summary plots, local waterfall plots, and force plots.

**Important:** SHAP explains model behavior and feature contributions. It does not establish that a feature causes late payment.

## 9. Project Structure

The Week 7 implementation is organized under `InvoiceIQ_Week6_Final/`.

```text
InvoiceIQ_Week6_Final/
│
├── datasets/
│   └── processed/
│       └── invoices_features_all.parquet
│
├── models/
│   ├── random_forest_calibrated_corrected.joblib
│   └── week5_gradient_boosting_capped_172_corrected.joblib
│
├── notebooks/
│   └── week7_shap_analysis.ipynb
│
├── reports/
│   ├── week6/
│   └── week7/
│       ├── swagger.png
│       ├── shap_global_importance.png
│       ├── shap_summary_plot.png
│       ├── waterfall_1930755138.png
│       └── force_1930755138.png
│
├── src/
│   ├── analytics/
│   └── api/
│       ├── main.py
│       ├── schemas.py
│       ├── services.py
│       ├── invoice_service.py
│       ├── customer_service.py
│       └── cashflow_service.py
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
└── README.md
```

Earlier internship deliverables and supporting files are also maintained in the repository.

## 10. Testing and Validation

The Week 7 API was tested using Pytest.

Test coverage includes:

- Health endpoint.
- Invoice details retrieval.
- Unknown invoice handling.
- Invoice explanation retrieval.
- Unknown invoice explanation handling.
- Customer risk endpoint.
- Cash-flow endpoint.

Latest recorded test result:

```text
7 passed, 1 warning
```

The warning relates to a Starlette test-client deprecation notice and did not affect test success.

## 11. Current Limitations

- Predictions depend on the quality and historical coverage of the dataset.
- Historical data does not automatically represent current business conditions.
- Cash-flow forecasts are estimates, not guaranteed collections.
- SHAP explanations describe model behavior, not causal relationships.
- The current API uses the developed project outputs and models; it is not yet a fully integrated production financial system.
- Authentication, production deployment, and live data integration require further implementation.

## 12. Future Development – Week 8

The final development phase will focus on integrating the completed modules into a unified InvoiceIQ application.

Planned areas:
- Integration of machine learning models and analytics.
- Final application interface.
- Invoice-level prediction workflow.
- Customer risk dashboard.
- Cash-flow forecasting dashboard.
- Explainable prediction interface.
- End-to-end testing.
- Final documentation and deployment preparation.

## 13. Repository

**GitHub:**  
https://github.com/pavan-1712-2003/invoice-payment-delay-platform

## 14. Conclusion

InvoiceIQ demonstrates an end-to-end AI/ML workflow for invoice payment intelligence.

Across Weeks 1–7, the project progressed from raw invoice data cleaning to machine learning, payment delay estimation, customer risk scoring, cash-flow forecasting, SHAP explainability, and FastAPI development.

The remaining Week 8 phase will focus on bringing these components together into the final integrated product.

---

**Project:** InvoiceIQ – Invoice Payment Delay & Cash-Flow Intelligence Platform  
**Progress:** Weeks 1–7 Completed  
**Next Phase:** Week 8 – Final Product Integration
