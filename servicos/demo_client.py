"""Script de demonstração da API de Predição de Inadimplência.

Pode ser executado de duas formas:
1. Modo local em memória (padrão --local): não exige subir servidor separado.
   python servicos/demo_client.py --local
2. Modo HTTP contra o servidor Uvicorn rodando em http://127.0.0.1:8000:
   python servicos/demo_client.py --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAMPLE_PROFILES: dict[str, dict[str, Any]] = {
    "Cliente A (Baixo Risco - Pagador Integral)": {
        "LIMIT_BAL": 300000.0,
        "SEX": 2,
        "EDUCATION": 1,
        "MARRIAGE": 1,
        "AGE": 38,
        "PAY_1": -1,
        "PAY_2": -1,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -1,
        "PAY_6": -1,
        "BILL_AMT1": 18000.0,
        "BILL_AMT2": 16500.0,
        "BILL_AMT3": 15000.0,
        "BILL_AMT4": 14200.0,
        "BILL_AMT5": 12000.0,
        "BILL_AMT6": 11500.0,
        "PAY_AMT1": 18000.0,
        "PAY_AMT2": 16500.0,
        "PAY_AMT3": 15000.0,
        "PAY_AMT4": 14200.0,
        "PAY_AMT5": 12000.0,
        "PAY_AMT6": 11500.0,
    },
    "Cliente B (Risco Moderado - Alta Utilização e 1º Atraso)": {
        "LIMIT_BAL": 60000.0,
        "SEX": 1,
        "EDUCATION": 2,
        "MARRIAGE": 2,
        "AGE": 27,
        "PAY_1": 1,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 52000.0,
        "BILL_AMT2": 49500.0,
        "BILL_AMT3": 48000.0,
        "BILL_AMT4": 45000.0,
        "BILL_AMT5": 43000.0,
        "BILL_AMT6": 41000.0,
        "PAY_AMT1": 1800.0,
        "PAY_AMT2": 2000.0,
        "PAY_AMT3": 1500.0,
        "PAY_AMT4": 1800.0,
        "PAY_AMT5": 1500.0,
        "PAY_AMT6": 1500.0,
    },
    "Cliente C (Alto Risco - Atrasos Recorrentes e Limite Estourado)": {
        "LIMIT_BAL": 30000.0,
        "SEX": 1,
        "EDUCATION": 3,
        "MARRIAGE": 2,
        "AGE": 25,
        "PAY_1": 2,
        "PAY_2": 2,
        "PAY_3": 3,
        "PAY_4": 2,
        "PAY_5": 2,
        "PAY_6": 2,
        "BILL_AMT1": 29800.0,
        "BILL_AMT2": 29500.0,
        "BILL_AMT3": 28900.0,
        "BILL_AMT4": 28200.0,
        "BILL_AMT5": 27500.0,
        "BILL_AMT6": 26800.0,
        "PAY_AMT1": 0.0,
        "PAY_AMT2": 500.0,
        "PAY_AMT3": 0.0,
        "PAY_AMT4": 0.0,
        "PAY_AMT5": 500.0,
        "PAY_AMT6": 0.0,
    },
}


def run_demo(client: Any) -> None:
    print("=" * 72)
    print("DEMONSTRAÇÃO DO MÓDULO DE SERVIÇO (API REST DE PREDIÇÃO)")
    print("=" * 72)

    health = client.get("/health")
    health.raise_for_status()
    print("\n[1] GET /health")
    print(json.dumps(health.json(), indent=2, ensure_ascii=False))

    info = client.get("/model/info")
    info.raise_for_status()
    info_data = info.json()
    print("\n[2] GET /model/info (Resumo)")
    print(
        f"  Modelo: {info_data['model_name']} v{info_data['model_version']} | "
        f"ROC-AUC Hold-out: {info_data['holdout_metrics'].get('roc_auc')} | "
        f"Threshold: {info_data['optimal_threshold']}"
    )

    print("\n[3] POST /predict (Predições Individuais)")
    for label, payload in SAMPLE_PROFILES.items():
        resp = client.post("/predict", json=payload)
        resp.raise_for_status()
        body = resp.json()
        print(f"\n  >> {label}")
        print(
            f"     Decisão: {body['default_label']} (classe={body['default_prediction']}) | "
            f"Probabilidade: {body['default_probability']*100:.2f}% | "
            f"Faixa de Risco: {body['risk_band']}"
        )
        print(f"     Ação sugerida: {body['recommended_action']}")

    print("\n[4] POST /predict/batch (Predição em Lote dos 3 Clientes)")
    batch_resp = client.post("/predict/batch", json={"clients": list(SAMPLE_PROFILES.values())})
    batch_resp.raise_for_status()
    batch_body = batch_resp.json()
    print(
        f"  Total analisado: {batch_body['total']} | "
        f"Inadimplentes previstos: {batch_body['predicted_defaults']} "
        f"({batch_body['default_rate_batch']*100:.1f}%)"
    )
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cliente de demonstração da API de crédito.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="URL base da API em execução.")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Executa a demonstração em memória via FastAPI TestClient sem precisar subir o Uvicorn.",
    )
    args = parser.parse_args()

    if args.local:
        from fastapi.testclient import TestClient
        from servicos.app import app

        with TestClient(app) as test_client:
            run_demo(test_client)
    else:
        with httpx.Client(base_url=args.url, timeout=15.0) as http_client:
            run_demo(http_client)


if __name__ == "__main__":
    main()
