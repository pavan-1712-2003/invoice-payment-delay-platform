from fastapi import FastAPI, HTTPException, Request, Response
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.api.services import predict_invoice
from src.api.public_schemas import (
    InvoicePredictionRequest,
    InvoicePredictionResponse,
)

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="InvoiceIQ Public API",
    description="Invoice Payment Delay Prediction API",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)


@app.get("/")
def home():
    return {
        "message": "Welcome to InvoiceIQ Public API",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "InvoiceIQ",
    }


@app.post(
    "/predict/invoice-risk",
    response_model=InvoicePredictionResponse,
)
@limiter.limit("10/minute")
def invoice_risk_prediction(
    request: Request,
    response: Response,
    data: InvoicePredictionRequest,
):
    try:
        return predict_invoice(data.model_dump())

    except (ValueError, KeyError):
        raise HTTPException(
            status_code=400,
            detail="Unable to process the prediction request.",
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal prediction error.",
        )
