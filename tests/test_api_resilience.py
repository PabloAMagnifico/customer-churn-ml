from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as api
SAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


def test_startup_fails_when_model_is_missing(monkeypatch, tmp_path):
    missing = tmp_path / "missing.joblib"
    metadata = tmp_path / "metadata.json"
    metadata.write_text('{"model_version":"test"}', encoding="utf-8")
    monkeypatch.setattr(api, "MODEL_PATH", missing)
    monkeypatch.setattr(api, "MODEL_METADATA_PATH", metadata)
    with pytest.raises(FileNotFoundError):
        with TestClient(api.app):
            pass


def test_startup_fails_when_metadata_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODEL_METADATA_PATH", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        with TestClient(api.app):
            pass


def test_health_returns_503_if_model_is_unavailable():
    with TestClient(api.app) as client:
        client.app.state.model = None
        response = client.get("/health")
        assert response.status_code == 503


def test_inference_exception_returns_500():
    class BrokenModel:
        def predict_proba(self, _):
            raise RuntimeError("simulated inference failure")

    with TestClient(api.app) as client:
        client.app.state.model = BrokenModel()
        response = client.post("/predict", json=SAMPLE)
        assert response.status_code == 500
        assert response.json()["detail"] == "No se pudo ejecutar la predicción."


def test_request_id_is_returned_in_header_and_body():
    with TestClient(api.app) as client:
        response = client.post("/predict", json=SAMPLE, headers={"X-Request-ID": "test-request-123"})
        assert response.status_code == 200
        assert response.headers["X-Request-ID"] == "test-request-123"
        assert response.json()["request_id"] == "test-request-123"
