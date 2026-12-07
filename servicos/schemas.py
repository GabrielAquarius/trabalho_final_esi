"""Esquemas Pydantic de entrada e saída da API de Predição de Inadimplência."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CreditClientInput(BaseModel):
    """Atributos de entrada de um cliente de cartão de crédito (23 features)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "LIMIT_BAL": 120000.0,
                "SEX": 2,
                "EDUCATION": 2,
                "MARRIAGE": 1,
                "AGE": 34,
                "PAY_1": 0,
                "PAY_2": 0,
                "PAY_3": 0,
                "PAY_4": 0,
                "PAY_5": 0,
                "PAY_6": 0,
                "BILL_AMT1": 28500.0,
                "BILL_AMT2": 26400.0,
                "BILL_AMT3": 24100.0,
                "BILL_AMT4": 22000.0,
                "BILL_AMT5": 19500.0,
                "BILL_AMT6": 18000.0,
                "PAY_AMT1": 5000.0,
                "PAY_AMT2": 4500.0,
                "PAY_AMT3": 4000.0,
                "PAY_AMT4": 3500.0,
                "PAY_AMT5": 3500.0,
                "PAY_AMT6": 3000.0,
            }
        }
    )

    LIMIT_BAL: float = Field(..., gt=0, description="Limite de crédito concedido (NT$)")
    SEX: int = Field(..., ge=1, le=2, description="Sexo (1=Masculino, 2=Feminino)")
    EDUCATION: int = Field(
        ...,
        ge=0,
        le=6,
        description="Escolaridade (1=Pós-graduação, 2=Universidade, 3=Ensino Médio, 4=Outros; 0/5/6 -> 4)",
    )
    MARRIAGE: int = Field(
        ...,
        ge=0,
        le=3,
        description="Estado civil (1=Casado, 2=Solteiro, 3=Outros; 0 -> 3)",
    )
    AGE: int = Field(..., ge=18, le=100, description="Idade do cliente em anos")

    PAY_1: int = Field(..., ge=-2, le=9, description="Status pagamento mês 1 (mais recente: -2 a 8)")
    PAY_2: int = Field(..., ge=-2, le=9, description="Status pagamento mês 2")
    PAY_3: int = Field(..., ge=-2, le=9, description="Status pagamento mês 3")
    PAY_4: int = Field(..., ge=-2, le=9, description="Status pagamento mês 4")
    PAY_5: int = Field(..., ge=-2, le=9, description="Status pagamento mês 5")
    PAY_6: int = Field(..., ge=-2, le=9, description="Status pagamento mês 6 (mais antigo)")

    BILL_AMT1: float = Field(..., description="Valor da fatura no mês 1 (pode ser negativo se saldo credor)")
    BILL_AMT2: float = Field(..., description="Valor da fatura no mês 2")
    BILL_AMT3: float = Field(..., description="Valor da fatura no mês 3")
    BILL_AMT4: float = Field(..., description="Valor da fatura no mês 4")
    BILL_AMT5: float = Field(..., description="Valor da fatura no mês 5")
    BILL_AMT6: float = Field(..., description="Valor da fatura no mês 6")

    PAY_AMT1: float = Field(..., ge=0, description="Valor pago no mês 1")
    PAY_AMT2: float = Field(..., ge=0, description="Valor pago no mês 2")
    PAY_AMT3: float = Field(..., ge=0, description="Valor pago no mês 3")
    PAY_AMT4: float = Field(..., ge=0, description="Valor pago no mês 4")
    PAY_AMT5: float = Field(..., ge=0, description="Valor pago no mês 5")
    PAY_AMT6: float = Field(..., ge=0, description="Valor pago no mês 6")


class PredictionResponse(BaseModel):
    """Resposta da predição unitária de inadimplência."""

    default_prediction: int = Field(..., description="Classe prevista (0=Adimplente, 1=Inadimplente)")
    default_label: str = Field(..., description="Rótulo legível da decisão")
    default_probability: float = Field(..., ge=0.0, le=1.0, description="Probabilidade estimada de inadimplência")
    risk_band: str = Field(..., description="Faixa de risco (Baixo, Moderado, Alto, Crítico)")
    threshold_used: float = Field(..., description="Limiar de decisão calibrado utilizado")
    recommended_action: str = Field(..., description="Recomendação operacional sugerida")
    model_name: str = Field(..., description="Nome do modelo campeão")
    model_version: str = Field(..., description="Versão do artefato do modelo")


class BatchPredictionRequest(BaseModel):
    """Requisição de predição em lote."""

    clients: list[CreditClientInput] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Resposta de predição em lote."""

    total: int
    predicted_defaults: int
    default_rate_batch: float
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Status de saúde do serviço."""

    status: str
    model_loaded: bool
    model_name: str
    model_version: str


class ModelInfoResponse(BaseModel):
    """Metadados e métricas do modelo campeão embarcado no serviço."""

    model_name: str
    model_version: str
    trained_at_utc: str
    optimal_threshold: float
    cv_best_roc_auc: float
    holdout_metrics: dict[str, Any]
    top_features: list[dict[str, Any]]
    input_features: list[str]
