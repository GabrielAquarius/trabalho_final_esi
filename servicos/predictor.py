"""Camada de inferência que encapsula o binário serializado do modelo campeão."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_dados.config import RAW_FEATURE_COLS
from pipeline_modelos.train_champion import CHAMPION_MODEL_PATH, MODEL_METADATA_PATH
from servicos.schemas import CreditClientInput, PredictionResponse


class CreditDefaultPredictor:
    """Carrega o Pipeline serializado (.joblib) e executa predições estruturadas."""

    def __init__(
        self,
        model_path: Path = CHAMPION_MODEL_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
    ) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.pipeline: Any = None
        self.metadata: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Carrega o binário do modelo campeão e seus metadados."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Binário do modelo não encontrado em '{self.model_path}'. "
                "Execute primeiro 'python pipeline_modelos/run_pipeline.py'."
            )
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Arquivo de metadados não encontrado em '{self.metadata_path}'."
            )

        self.pipeline = joblib.load(self.model_path)
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", "Unknown"))

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "1.0.0"))

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("optimal_threshold", 0.5))

    def _classify_risk(self, probability: float) -> tuple[str, str]:
        thr = self.threshold
        if probability < 0.30:
            return "Baixo", "Manter limite atual e acompanhamento padrão."
        if probability < thr:
            return "Moderado", "Monitorar utilização de limite e enviar lembrete preventivo antes do vencimento."
        if probability < 0.72:
            return "Alto", "Acionar política preventiva: restringir aumento de limite e oferecer parcelamento assistido."
        return "Crítico", "Prioridade máxima de contato preventivo, bloqueio de expansão de crédito e renegociação."

    def _to_response(self, probability: float) -> PredictionResponse:
        prob = round(float(probability), 4)
        pred = 1 if probability >= self.threshold else 0
        risk_band, action = self._classify_risk(probability)
        return PredictionResponse(
            default_prediction=pred,
            default_label="Inadimplente" if pred == 1 else "Adimplente",
            default_probability=prob,
            risk_band=risk_band,
            threshold_used=round(self.threshold, 4),
            recommended_action=action,
            model_name=self.model_name,
            model_version=self.model_version,
        )

    def predict_batch(self, clients: list[CreditClientInput]) -> list[PredictionResponse]:
        """Executa inferência em lote utilizando exatamente o schema de entrada do Pipeline."""
        records = [client.model_dump() for client in clients]
        df = pd.DataFrame(records)[RAW_FEATURE_COLS]
        probas = self.pipeline.predict_proba(df)[:, 1]
        return [self._to_response(float(p)) for p in probas]

    def predict_one(self, client: CreditClientInput) -> PredictionResponse:
        """Executa inferência unitária para um único cliente."""
        return self.predict_batch([client])[0]
