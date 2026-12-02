"""Testes automatizados do Módulo de Serviço (FastAPI)."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from servicos.app import app
from servicos.demo_client import SAMPLE_PROFILES

client = TestClient(app)


def test_demo_page_serves_html() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Predição de Inadimplência" in resp.text


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_name"]


def test_model_info_endpoint() -> None:
    resp = client.get("/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["input_features"]) == 23
    assert 0.0 < data["optimal_threshold"] < 1.0
    assert data["holdout_metrics"]["roc_auc"] > 0.70


def test_predict_low_vs_high_risk() -> None:
    low_payload = SAMPLE_PROFILES["Cliente A (Baixo Risco - Pagador Integral)"]
    high_payload = SAMPLE_PROFILES["Cliente C (Alto Risco - Atrasos Recorrentes e Limite Estourado)"]

    resp_low = client.post("/predict", json=low_payload)
    resp_high = client.post("/predict", json=high_payload)

    assert resp_low.status_code == 200
    assert resp_high.status_code == 200

    low_data = resp_low.json()
    high_data = resp_high.json()

    assert low_data["default_probability"] < high_data["default_probability"]
    assert low_data["default_prediction"] == 0
    assert high_data["default_prediction"] == 1


def test_predict_batch_endpoint() -> None:
    payload = {"clients": list(SAMPLE_PROFILES.values())}
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 3
    assert len(data["predictions"]) == 3
    assert 0 <= data["predicted_defaults"] <= 3


def test_predict_validation_error_on_invalid_payload() -> None:
    bad_payload = dict(SAMPLE_PROFILES["Cliente A (Baixo Risco - Pagador Integral)"])
    bad_payload["LIMIT_BAL"] = -1000.0  # Inválido: limite deve ser > 0
    bad_payload["AGE"] = 12  # Inválido: idade mínima 18
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422
