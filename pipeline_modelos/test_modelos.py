"""Testes automatizados do Módulo de Pipeline de Modelos (Etapa 2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_dados.config import RAW_FEATURE_COLS, TEST_DATA_PATH
from pipeline_modelos.experiments import EXPERIMENT_CSV_PATH, get_candidate_models
from pipeline_modelos.features import (
    ENGINEERED_FEATURE_COLS,
    CreditFeatureEngineer,
    build_model_pipeline,
    get_transformed_feature_names,
)
from pipeline_modelos.train_champion import (
    CHAMPION_MODEL_PATH,
    MODEL_METADATA_PATH,
    _compute_metrics,
    _find_optimal_threshold,
)


def _make_base_client(**overrides: float | int) -> dict[str, float | int]:
    """Cria um registro sintético válido com as 23 features de entrada."""
    record: dict[str, float | int] = {
        "LIMIT_BAL": 100000.0,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 32,
        "PAY_1": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 25000.0,
        "BILL_AMT2": 24000.0,
        "BILL_AMT3": 22000.0,
        "BILL_AMT4": 20000.0,
        "BILL_AMT5": 18000.0,
        "BILL_AMT6": 16000.0,
        "PAY_AMT1": 5000.0,
        "PAY_AMT2": 4500.0,
        "PAY_AMT3": 4000.0,
        "PAY_AMT4": 3500.0,
        "PAY_AMT5": 3000.0,
        "PAY_AMT6": 3000.0,
    }
    record.update(overrides)
    return record


# ---------------------------------------------------------------------------
# 1. Testes Unitários de Engenharia de Atributos e Pipeline (features.py)
# ---------------------------------------------------------------------------


def test_feature_engineer_output_schema_and_ndarray_input() -> None:
    """Garante 41 colunas de saída (23 brutas + 18 derivadas), sem NaN/inf, para DataFrame e ndarray."""
    df_in = pd.DataFrame([_make_base_client(), _make_base_client(LIMIT_BAL=250000.0, PAY_1=-1)])[
        RAW_FEATURE_COLS
    ]
    engineer = CreditFeatureEngineer()
    df_out = engineer.fit_transform(df_in)

    expected_cols = RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS
    assert list(df_out.columns) == expected_cols
    assert list(engineer.get_feature_names_out()) == expected_cols
    assert df_out.shape == (2, 41)
    assert not df_out.isna().any().any()
    assert np.isfinite(df_out.to_numpy(dtype=float)).all()

    # Também deve funcionar caso receba um numpy.ndarray posicional (que promove inteiros para float64)
    df_from_array = engineer.transform(df_in.to_numpy())
    pd.testing.assert_frame_equal(df_out, df_from_array, check_dtype=False)


def test_feature_engineer_edge_cases() -> None:
    """Valida divisão por zero em faturas zeradas, faturas negativas (saldo credor) e códigos desconhecidos."""
    df_edge = pd.DataFrame(
        [
            # Faturas todas zeradas e sem pagamento
            _make_base_client(
                LIMIT_BAL=0.0,
                EDUCATION=0,
                MARRIAGE=0,
                BILL_AMT1=0.0,
                BILL_AMT2=0.0,
                BILL_AMT3=0.0,
                BILL_AMT4=0.0,
                BILL_AMT5=0.0,
                BILL_AMT6=0.0,
                PAY_AMT1=0.0,
                PAY_AMT2=0.0,
                PAY_AMT3=0.0,
                PAY_AMT4=0.0,
                PAY_AMT5=0.0,
                PAY_AMT6=0.0,
            ),
            # Fatura negativa (saldo credor) com pagamento positivo e códigos fora do dicionário
            _make_base_client(
                EDUCATION=99,
                MARRIAGE=99,
                BILL_AMT1=-1500.0,
                BILL_AMT2=-500.0,
                BILL_AMT3=0.0,
                BILL_AMT4=0.0,
                BILL_AMT5=0.0,
                BILL_AMT6=0.0,
                PAY_AMT1=2000.0,
            ),
            # Pagamento muito acima da fatura (deve respeitar clip em 5.0)
            _make_base_client(BILL_AMT1=100.0, PAY_AMT1=9999.0),
        ]
    )[RAW_FEATURE_COLS]

    df_out = CreditFeatureEngineer().fit_transform(df_edge)

    assert not df_out.isna().any().any()
    assert np.isfinite(df_out.to_numpy(dtype=float)).all()

    # Consolidação defensiva de categorias
    assert list(df_out["EDUCATION"]) == [4, 4, 2]
    assert list(df_out["MARRIAGE"]) == [3, 3, 1]

    # Razões protegidas e limitadas a [0.0, 5.0]
    assert df_out.loc[0, "PAY_TO_BILL_1"] == 0.0
    assert df_out.loc[0, "TOTAL_PAY_TO_BILL"] == 0.0
    assert df_out.loc[1, "PAY_TO_BILL_1"] == 1.0  # Fatura <= 0 com pagamento > 0 -> fallback 1.0
    assert df_out.loc[2, "PAY_TO_BILL_1"] == 5.0  # Clip superior em 5.0


def test_engineered_features_exact_values() -> None:
    """Confere a exatidão matemática das features financeiras derivadas em um caso conhecido."""
    client = _make_base_client(
        LIMIT_BAL=100000.0,
        PAY_1=2,
        PAY_2=1,
        PAY_3=0,
        PAY_4=-1,
        PAY_5=-2,
        PAY_6=0,
        BILL_AMT1=50000.0,
        BILL_AMT2=40000.0,
        BILL_AMT3=30000.0,
        BILL_AMT4=0.0,
        BILL_AMT5=0.0,
        BILL_AMT6=20000.0,
        PAY_AMT1=10000.0,
        PAY_AMT2=10000.0,
        PAY_AMT3=10000.0,
        PAY_AMT4=0.0,
        PAY_AMT5=0.0,
        PAY_AMT6=5000.0,
    )
    row = CreditFeatureEngineer().fit_transform(pd.DataFrame([client])[RAW_FEATURE_COLS]).iloc[0]

    assert np.isclose(row["UTIL_1"], 0.50)
    assert np.isclose(row["UTIL_MAX"], 0.50)
    assert np.isclose(row["UTIL_TREND"], 0.30)  # (50k - 20k) / 100k
    assert np.isclose(row["PAY_TOTAL"], 35000.0)
    assert np.isclose(row["PAY_TO_BILL_1"], 0.20)  # 10k / 50k
    assert np.isclose(row["TOTAL_PAY_TO_BILL"], 0.25)  # 35k / 140k
    assert row["MAX_PAY_DELAY"] == 2.0
    assert row["MIN_PAY_STATUS"] == -2.0
    assert np.isclose(row["MEAN_PAY_STATUS"], 0.0)
    assert row["NUM_DELAY_MONTHS"] == 2.0
    assert row["NUM_SEVERE_DELAY_MONTHS"] == 1.0
    assert row["PAY_DELAY_TREND"] == 2.0  # PAY_1 (2) - PAY_6 (0)
    assert row["ZERO_BILL_MONTHS"] == 2.0


def test_build_model_pipeline_fit_predict_and_unknown_categories() -> None:
    """Garante que o Pipeline completo treina, extrai nomes de features e suporta categorias inéditas."""
    df_sample = pd.read_csv(TEST_DATA_PATH).head(60)
    X_sample = df_sample[RAW_FEATURE_COLS]
    y_sample = df_sample["default"].astype(int)

    pipe = build_model_pipeline(LogisticRegression(max_iter=500, random_state=42))
    pipe.fit(X_sample, y_sample)

    feat_names = get_transformed_feature_names(pipe)
    assert len(feat_names) > len(RAW_FEATURE_COLS) + len(ENGINEERED_FEATURE_COLS)

    # Inferência com categoria inédita em SEX (OneHotEncoder handle_unknown="ignore")
    unseen_client = pd.DataFrame([_make_base_client(SEX=9, EDUCATION=99, MARRIAGE=99)])[RAW_FEATURE_COLS]
    proba = pipe.predict_proba(unseen_client)
    assert proba.shape == (1, 2)
    assert np.isclose(proba.sum(axis=1), 1.0).all()
    assert ((proba >= 0.0) & (proba <= 1.0)).all()


# ---------------------------------------------------------------------------
# 2. Testes Unitários de Métricas e Calibração de Limiar (train_champion.py)
# ---------------------------------------------------------------------------


def test_find_optimal_threshold() -> None:
    """Verifica que a busca de threshold seleciona o ponto de máximo F1 dentro de [0.20, 0.80]."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_proba = np.array([0.05, 0.12, 0.25, 0.35, 0.402, 0.598, 0.65, 0.74, 0.85, 0.92])

    best_thr, curve_df = _find_optimal_threshold(y_true, y_proba)

    assert 0.20 <= best_thr <= 0.80
    assert set(curve_df.columns) == {"threshold", "f1", "precision", "recall"}
    assert np.isclose(curve_df["f1"].max(), 1.0)
    assert best_thr == 0.405


def test_compute_metrics_consistency() -> None:
    """Garante completude das métricas calculadas e soma consistente da matriz de confusão."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.10, 0.60, 0.20, 0.30, 0.80, 0.90])

    metrics = _compute_metrics(y_true, y_proba, threshold=0.50)
    cm = metrics["confusion_matrix"]

    assert cm == {
        "true_negative": 2,
        "false_positive": 1,
        "false_negative": 1,
        "true_positive": 2,
    }
    assert sum(cm.values()) == len(y_true)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert np.isclose(metrics["accuracy"], 4 / 6, atol=1e-4)
    assert np.isclose(metrics["f1_score"], 2 / 3, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Testes de Contrato dos Artefatos e Sanidade do Modelo Campeão
# ---------------------------------------------------------------------------


def test_experiment_results_ranking_contract() -> None:
    """Verifica que os 6 modelos candidatos foram avaliados e ordenados por ROC-AUC."""
    assert EXPERIMENT_CSV_PATH.exists(), f"Arquivo ausente: {EXPERIMENT_CSV_PATH}"
    results_df = pd.read_csv(EXPERIMENT_CSV_PATH)
    expected_models = set(get_candidate_models(scale_pos_weight=3.5).keys())

    assert set(results_df["model"]) == expected_models
    assert not results_df.isna().any().any()
    assert results_df["roc_auc_mean"].is_monotonic_decreasing


def test_champion_artifact_and_metadata_contract() -> None:
    """Valida integridade do binário .joblib, metadados e pisos mínimos de desempenho no hold-out."""
    assert CHAMPION_MODEL_PATH.exists(), f"Binário ausente: {CHAMPION_MODEL_PATH}"
    assert MODEL_METADATA_PATH.exists(), f"Metadados ausentes: {MODEL_METADATA_PATH}"

    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    results_df = pd.read_csv(EXPERIMENT_CSV_PATH)
    assert metadata["model_name"] == results_df.iloc[0]["model"]
    assert metadata["input_features"] == RAW_FEATURE_COLS
    assert 0.20 <= metadata["optimal_threshold"] <= 0.80

    holdout = metadata["holdout_test_metrics_at_optimal_threshold"]
    assert holdout["roc_auc"] > 0.75
    assert holdout["pr_auc"] > 0.50
    assert holdout["f1_score"] > 0.50

    pipeline = joblib.load(CHAMPION_MODEL_PATH)
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps.keys()) == ["feature_engineer", "preprocessor", "classifier"]


def test_champion_directional_business_sanity() -> None:
    """Garante que o modelo campeão separa corretamente um perfil de baixo risco de um de alto risco."""
    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        threshold = float(json.load(f)["optimal_threshold"])

    pipeline = joblib.load(CHAMPION_MODEL_PATH)

    low_risk = _make_base_client(
        LIMIT_BAL=300000.0,
        SEX=2,
        EDUCATION=1,
        MARRIAGE=1,
        AGE=38,
        PAY_1=-1,
        PAY_2=-1,
        PAY_3=-1,
        PAY_4=-1,
        PAY_5=-1,
        PAY_6=-1,
        BILL_AMT1=18000.0,
        BILL_AMT2=16500.0,
        BILL_AMT3=15000.0,
        BILL_AMT4=14200.0,
        BILL_AMT5=12000.0,
        BILL_AMT6=11500.0,
        PAY_AMT1=18000.0,
        PAY_AMT2=16500.0,
        PAY_AMT3=15000.0,
        PAY_AMT4=14200.0,
        PAY_AMT5=12000.0,
        PAY_AMT6=11500.0,
    )
    high_risk = _make_base_client(
        LIMIT_BAL=30000.0,
        SEX=1,
        EDUCATION=3,
        MARRIAGE=2,
        AGE=25,
        PAY_1=2,
        PAY_2=2,
        PAY_3=3,
        PAY_4=2,
        PAY_5=2,
        PAY_6=2,
        BILL_AMT1=29800.0,
        BILL_AMT2=29500.0,
        BILL_AMT3=28900.0,
        BILL_AMT4=28200.0,
        BILL_AMT5=27500.0,
        BILL_AMT6=26800.0,
        PAY_AMT1=0.0,
        PAY_AMT2=500.0,
        PAY_AMT3=0.0,
        PAY_AMT4=0.0,
        PAY_AMT5=500.0,
        PAY_AMT6=0.0,
    )

    df_profiles = pd.DataFrame([low_risk, high_risk])[RAW_FEATURE_COLS]
    prob_low, prob_high = pipeline.predict_proba(df_profiles)[:, 1]

    assert prob_low < threshold < prob_high
