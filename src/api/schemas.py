from typing import Any
from datetime import date
from pydantic import BaseModel, Field, model_validator

class InvoicePredictionRequest(BaseModel):

    business_code: str
    invoice_currency: str
    document_type: str
    cust_payment_terms: str

    total_open_amount: float = Field(
        ge=0, le=1_000_000_000_000, allow_inf_nan=False
    )

    invoice_year: int = Field(ge=1900, le=2100)
    invoice_month: int = Field(ge=1, le=12)
    invoice_day: int = Field(ge=1, le=31)
    invoice_day_of_week: int = Field(ge=0, le=6)

    payment_term_days: int = Field(ge=0, le=365)
    posting_to_due_days: int = Field(ge=-365, le=365)

    is_due_date_anomaly: int = Field(ge=0, le=1)
    has_customer_payment_history: int = Field(ge=0, le=1)

    customer_previous_invoice_count: int = Field(ge=0)
    customer_previous_cleared_count: int = Field(ge=0)

    customer_previous_late_rate: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False
    )

    customer_previous_avg_delay: float | None = Field(
        default=None, ge=-3650, le=3650, allow_inf_nan=False
    )

    customer_previous_median_delay: float | None = Field(
        default=None, ge=-3650, le=3650, allow_inf_nan=False
    )

    @model_validator(mode="after")
    def validate_invoice_date(self):
        date(
            self.invoice_year,
            self.invoice_month,
            self.invoice_day
        )
        return self

    @model_validator(mode="after")
    def validate_customer_history(self):

        if (
            self.customer_previous_cleared_count
            > self.customer_previous_invoice_count
        ):
            raise ValueError(
                "Cleared invoice count cannot exceed previous invoice count."
            )

        if self.has_customer_payment_history == 0:

            if (
                self.customer_previous_invoice_count != 0
                or self.customer_previous_cleared_count != 0
            ):
                raise ValueError(
                    "Customer history counts must be zero when history flag is 0."
                )

            if self.customer_previous_late_rate not in (None, 0):
                raise ValueError(
                    "Historical late rate must be zero or null when no history exists."
                )

            if self.customer_previous_avg_delay not in (None, 0):
                raise ValueError(
                    "Historical average delay must be zero or null when no history exists."
                )

            if self.customer_previous_median_delay not in (None, 0):
                raise ValueError(
                    "Historical median delay must be zero or null when no history exists."
                )

        if (
            self.has_customer_payment_history == 1
            and self.customer_previous_invoice_count == 0
        ):
            raise ValueError(
                "Customer history flag cannot be 1 when no previous invoices exist."
            )

        return self

class InvoicePredictionResponse(BaseModel):
    late_payment_probability: float
    expected_delay_days: float
    invoice_risk: str

class CustomerRiskItem(BaseModel):
    cust_number: str
    customer_name: str
    customer_name_variants: int
    invoice_currency: str
    currency_count: int
    open_invoice_count: int
    outstanding_amount: float
    average_late_probability: float
    average_expected_delay: float
    historical_late_rate: float | None = None
    historical_avg_delay: float | None = None
    previous_invoice_count: int
    customer_risk_score: float
    customer_risk_category: str
    exposure_percentile: float
    history_confidence: str
    historical_data_available: bool


class CustomerRiskResponse(BaseModel):
    total_customers: int
    customers: list[CustomerRiskItem]
class CashflowForecastItem(BaseModel):
    currency: str
    horizon_days: int
    scenario: str
    outstanding_amount: float
    estimated_collection_amount: float
    estimated_collection_invoice_count: float


class CashflowKPI(BaseModel):
    currency: str
    open_invoice_count: int
    outstanding_amount: float
    expected_30_day_collections: float
    expected_90_day_collections: float
    high_risk_customer_count: int


class CashflowResponse(BaseModel):
    forecast: list[CashflowForecastItem]
    kpis: list[CashflowKPI]
class SHAPReason(BaseModel):
    feature: str
    value: Any
    reason: str
    shap_value: float
    direction: str


class InvoiceExplanationResponse(BaseModel):
    invoice_id: str
    baseline_probability: float
    predicted_probability: float
    top_reasons: list[SHAPReason]
