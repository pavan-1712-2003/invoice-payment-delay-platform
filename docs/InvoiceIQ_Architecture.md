# InvoiceIQ – System Architecture

## 1. Project Overview

InvoiceIQ is an AI/ML-based Invoice Payment Delay and Cash-Flow Intelligence Platform.

It uses historical invoice data, machine learning models, a FastAPI backend, and a Streamlit frontend to provide invoice risk predictions, customer risk scores, cash-flow forecasts, and explainable AI results.

## 2. Architecture Diagram

```mermaid
flowchart TD
    A["Historical Invoice Dataset"] --> B["Data Cleaning and Feature Engineering"]
    B --> C["Processed Invoice Features<br/>invoices_features_all.parquet"]

    C --> D["Analytics Layer"]

    I["Corrected Random Forest Classifier"] --> E["Invoice Risk Scoring"]
    J["Corrected Gradient Boosting Regressor"] --> E

    D --> E
    D --> F["Customer Risk Scoring"]
    D --> G["Cash-Flow Forecasting"]
    D --> H["SHAP Explainability"]

    K["Streamlit Frontend<br/>Dashboard and 4 Analysis Pages"] --> L["FastAPI Backend"]
    L --> M["API Routes and Validation Schemas"]

    M --> E
    M --> F
    M --> G
    M --> H

    E --> N["Invoice Risk Results"]
    F --> O["Customer Risk Results"]
    G --> P["Cash-Flow Forecasts"]
    H --> Q["SHAP Explanations"]

    N --> K
    O --> K
    P --> K
    Q --> K
