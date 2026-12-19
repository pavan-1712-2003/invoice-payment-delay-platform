import os
os.environ["MPLBACKEND"] = "Agg"

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_invoice_details_success():
    response = client.get("/invoice/2960623488")

    assert response.status_code == 200
    assert response.json()["invoice_id"] == "2960623488"


def test_invoice_not_found():
    response = client.get("/invoice/999999999999")

    assert response.status_code == 404


def test_explain_invoice_success():
    response = client.get("/explain/2960623488")

    assert response.status_code == 200

    data = response.json()

    assert data["invoice_id"] == "2960623488"
    assert data["predicted_probability"] > 0
    assert len(data["top_reasons"]) == 5
    assert "reason" in data["top_reasons"][0]


def test_explain_invoice_not_found():
    response = client.get("/explain/999999999999")

    assert response.status_code == 404


def test_customers_risk_endpoint():
    response = client.get("/customers/risk")

    assert response.status_code == 200
    assert len(response.json()) > 0


def test_cashflow_endpoint():
    response = client.get("/cashflow")

    assert response.status_code == 200
    assert len(response.json()) > 0