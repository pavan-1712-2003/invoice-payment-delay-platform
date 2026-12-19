from src.api.cashflow_service import get_cashflow_forecast
from src.api.invoice_service import get_invoice_details
import pandas as pd
from fastapi import FastAPI, HTTPException
from src.analytics.shap_service import explain_invoice

from src.api.services import predict_invoice
from src.api.schemas import (
    InvoicePredictionRequest,
    InvoicePredictionResponse,
    CustomerRiskResponse,
    CashflowResponse,
    InvoiceExplanationResponse,
)
from src.api.customer_service import get_customer_risk_scores
from typing import Any

app = FastAPI(
    title="InvoiceIQ API",
    description="Invoice Payment Delay and Cash-Flow Intelligence Platform",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to InvoiceIQ API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "InvoiceIQ"
    }
@app.get("/invoice/{invoice_id}")
def invoice_details(invoice_id: str):
    try:
        return get_invoice_details(invoice_id)

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )
@app.get(
    "/explain/{invoice_id}",
    response_model=InvoiceExplanationResponse
)
def invoice_explanation(invoice_id: str):
    try:
        return explain_invoice(invoice_id)

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )        

@app.post(
    "/predict/invoice-risk",
    response_model=InvoicePredictionResponse
)
def invoice_risk_prediction(data: InvoicePredictionRequest):
    try:
        result = predict_invoice(data.model_dump())
        return result

    except (ValueError, KeyError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@app.get(
    "/customers/risk",
    response_model=CustomerRiskResponse
)
def customer_risk_prediction():
    try:
        customer_scores = get_customer_risk_scores()

        # Replace missing values with JSON-compatible null values.
        records = (
            customer_scores.astype(object)
            .where(pd.notna(customer_scores), None)
            .to_dict(orient="records")
        )

        return {
            "total_customers": len(records),
            "customers": records
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=400, detail=str(error))
@app.get(
    "/cashflow",
    response_model=CashflowResponse
)
def cashflow_forecast():
    try:
        return get_cashflow_forecast()

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except (ValueError, KeyError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )