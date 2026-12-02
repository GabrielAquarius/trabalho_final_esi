"""API REST em FastAPI (Etapa 3 - Módulo de Serviço).

Encapsula o binário do modelo campeão treinado para predição de inadimplência
de cartão de crédito, oferecendo endpoints REST, documentação OpenAPI (/docs)
e interface web interativa de demonstração (/).
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from servicos.predictor import CreditDefaultPredictor
from servicos.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CreditClientInput,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

_predictor: CreditDefaultPredictor | None = None


def get_predictor() -> CreditDefaultPredictor:
    global _predictor
    if _predictor is None:
        _predictor = CreditDefaultPredictor()
    return _predictor


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    get_predictor()
    yield


app = FastAPI(
    title="API de Predição de Inadimplência de Cartão de Crédito",
    description=(
        "Serviço REST desenvolvido para o Trabalho Final de Engenharia de Sistemas Inteligentes "
        "(CK0444 - UFC). Encapsula o pipeline completo do modelo campeão para estimar a "
        "probabilidade de inadimplência no próximo mês."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_page() -> HTMLResponse:
    """Serve a interface web de demonstração do serviço."""
    if not INDEX_HTML_PATH.exists():
        return HTMLResponse("<h1>API ativa. Acesse <a href='/docs'>/docs</a> para testar.</h1>")
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["Monitoramento"])
def health_check() -> HealthResponse:
    """Verifica disponibilidade da API e carregamento do binário do modelo."""
    try:
        predictor = get_predictor()
        return HealthResponse(
            status="ok",
            model_loaded=predictor.pipeline is not None,
            model_name=predictor.model_name,
            model_version=predictor.model_version,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Modelo indisponível: {exc}") from exc


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Modelo"])
def model_info() -> ModelInfoResponse:
    """Retorna metadados, métricas de hold-out e principais features do modelo campeão."""
    predictor = get_predictor()
    meta = predictor.metadata
    return ModelInfoResponse(
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        trained_at_utc=str(meta.get("trained_at_utc", "")),
        optimal_threshold=predictor.threshold,
        cv_best_roc_auc=float(meta.get("cv_best_roc_auc", 0.0)),
        holdout_metrics=meta.get("holdout_test_metrics_at_optimal_threshold", {}),
        top_features=meta.get("top_features", [])[:10],
        input_features=meta.get("input_features", []),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predição"])
def predict_single(payload: CreditClientInput) -> PredictionResponse:
    """Realiza a predição de inadimplência para um único cliente."""
    predictor = get_predictor()
    return predictor.predict_one(payload)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predição"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Realiza a predição de inadimplência em lote (até 500 clientes por requisição)."""
    predictor = get_predictor()
    predictions = predictor.predict_batch(payload.clients)
    defaults = sum(p.default_prediction for p in predictions)
    total = len(predictions)
    return BatchPredictionResponse(
        total=total,
        predicted_defaults=defaults,
        default_rate_batch=round(defaults / max(total, 1), 4),
        predictions=predictions,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("servicos.app:app", host="127.0.0.1", port=8000, reload=False)
