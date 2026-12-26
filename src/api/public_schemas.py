from datetime import date
from pydantic import BaseModel, Field, field_validator, model_validator


BUSINESS_CODES = {
    "CA02", "U001", "U002", "U005", "U007", "U013"
}

CURRENCIES = {"CAD", "USD"}
DOCUMENT_TYPES = {"RV", "X2"}

PAYMENT_TERMS = {
    "BR12", "BR56", "C106", "CA10", "CA30", "CAB1", "CAX2",
    "NA10", "NA25", "NA31", "NA32", "NA38", "NA3B", "NA3F",
    "NA84", "NA8Q", "NA9X", "NAA8", "NAAW", "NAAX", "NAB1",
    "NABD", "NABG", "NAC6", "NACB", "NAD1", "NAD4", "NAD5",
    "NAD8", "NAG2", "NAGD", "NAH4", "NAM1", "NAM2", "NAM3",
    "NAM4", "NATH", "NATJ", "NATK", "NATL", "NATM", "NAU5",
    "NAUP", "NAUY", "NAUZ", "NAV2", "NAV9", "NAVC", "NAVD",
    "NAVE", "NAVF", "NAVL", "NAVM", "NAVQ", "NAVR", "NAWM",
    "NAWN", "NAWP", "NAX2"
}


class InvoicePredictionRequest(BaseModel):

    business_code: str = Field(min_length=1, max_length=10)
    invoice_currency: str = Field(min_length=1, max_length=3)
    document_type: str = Field(min_length=1, max_length=5)
    cust_payment_terms: str = Field(min_length=1, max_length=10)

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

    customer_previous_invoice_count: int = Field(
        ge=0, le=1_000_000
    )
    customer_previous_cleared_count: int = Field(
        ge=0, le=1_000_000
    )

    customer_previous_late_rate: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False
    )
    customer_previous_avg_delay: float | None = Field(
        default=None, ge=-3650, le=3650, allow_inf_nan=False
    )
    customer_previous_median_delay: float | None = Field(
        default=None, ge=-3650, le=3650, allow_inf_nan=False
    )

    @field_validator("business_code")
    @classmethod
    def validate_business_code(cls, value):
        if value not in BUSINESS_CODES:
            raise ValueError("Unsupported business code.")
        return value

    @field_validator("invoice_currency")
    @classmethod
    def validate_currency(cls, value):
        if value not in CURRENCIES:
            raise ValueError("Unsupported invoice currency.")
        return value

    @field_validator("document_type")
    @classmethod
    def validate_document_type(cls, value):
        if value not in DOCUMENT_TYPES:
            raise ValueError("Unsupported document type.")
        return value

    @field_validator("cust_payment_terms")
    @classmethod
    def validate_payment_terms(cls, value):
        if value not in PAYMENT_TERMS:
            raise ValueError("Unsupported customer payment terms.")
        return value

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
                    "History counts must be zero when history flag is 0."
                )

            if self.customer_previous_late_rate not in (None, 0):
                raise ValueError(
                    "Historical late rate must be zero or null without history."
                )

            if self.customer_previous_avg_delay not in (None, 0):
                raise ValueError(
                    "Historical average delay must be zero or null without history."
                )

            if self.customer_previous_median_delay not in (None, 0):
                raise ValueError(
                    "Historical median delay must be zero or null without history."
                )

        if (
            self.has_customer_payment_history == 1
            and self.customer_previous_invoice_count == 0
        ):
            raise ValueError(
                "History flag cannot be 1 when no previous invoices exist."
            )

        if self.customer_previous_cleared_count == 0:

            if self.customer_previous_late_rate not in (None, 0):
                raise ValueError(
                    "Late rate must be zero or null when no invoices were cleared."
                )

            if self.customer_previous_avg_delay not in (None, 0):
                raise ValueError(
                    "Average delay must be zero or null when no invoices were cleared."
                )

            if self.customer_previous_median_delay not in (None, 0):
                raise ValueError(
                    "Median delay must be zero or null when no invoices were cleared."
                )

        return self


class InvoicePredictionResponse(BaseModel):
    late_payment_probability: float = Field(ge=0, le=1)
    expected_delay_days: float
    invoice_risk: str
