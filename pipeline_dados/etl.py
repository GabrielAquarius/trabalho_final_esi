"""Extração, limpeza, tratamento, validação e carga dos dados (ETL)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline_dados.config import (
    BILL_AMT_COLS,
    COLUMN_RENAME_MAP,
    DATA_OUTPUTS_DIR,
    EDUCATION_VALID_MAP,
    ID_COL,
    MARRIAGE_VALID_MAP,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    PROCESSED_DATA_PATH,
    QUALITY_REPORT_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURE_COLS,
    TARGET_COL,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)


def extract_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Extrai o conjunto de dados bruto a partir do arquivo CSV original."""
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de dados brutos não encontrado em: {path}")
    df = pd.read_csv(path)
    return df


def clean_and_transform(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Executa limpeza, padronização de nomes, consolidação de domínios e remoção de duplicatas.

    Retorna o DataFrame tratado (com as 23 features limpas + alvo) e um relatório
    estruturado com todas as decisões e contagens aplicadas.
    """
    report: dict[str, Any] = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_shape": [int(df_raw.shape[0]), int(df_raw.shape[1])],
        "missing_values_raw": {col: int(cnt) for col, cnt in df_raw.isna().sum().items()},
    }

    df = df_raw.copy()

    # 1. Padronização de nomes de colunas (PAY_0 -> PAY_1, default.payment.next.month -> default)
    df = df.rename(columns=COLUMN_RENAME_MAP)
    report["renamed_columns"] = COLUMN_RENAME_MAP

    # 2. Remoção do identificador artificial (ID), sem poder preditivo
    if ID_COL in df.columns:
        report["unique_ids"] = int(df[ID_COL].nunique())
        df = df.drop(columns=[ID_COL])
        report["dropped_columns"] = [ID_COL]

    # 3. Auditoria e consolidação de códigos não documentados em EDUCATION e MARRIAGE
    edu_before = {str(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()}
    mar_before = {str(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()}

    undoc_edu_count = int(df["EDUCATION"].isin([0, 5, 6]).sum())
    undoc_mar_count = int(df["MARRIAGE"].isin([0]).sum())

    df["EDUCATION"] = df["EDUCATION"].map(EDUCATION_VALID_MAP).astype(int)
    df["MARRIAGE"] = df["MARRIAGE"].map(MARRIAGE_VALID_MAP).astype(int)

    edu_after = {str(k): int(v) for k, v in df["EDUCATION"].value_counts().sort_index().items()}
    mar_after = {str(k): int(v) for k, v in df["MARRIAGE"].value_counts().sort_index().items()}

    report["categorical_consolidation"] = {
        "EDUCATION": {
            "undocumented_codes_remapped": [0, 5, 6],
            "remapped_to": 4,
            "affected_rows": undoc_edu_count,
            "before": edu_before,
            "after": edu_after,
        },
        "MARRIAGE": {
            "undocumented_codes_remapped": [0],
            "remapped_to": 3,
            "affected_rows": undoc_mar_count,
            "before": mar_before,
            "after": mar_after,
        },
    }

    # 4. Remoção de registros exatamente duplicados (mesmas 23 features e mesmo alvo)
    rows_before_dedup = len(df)
    exact_duplicates = int(df.duplicated(keep="first").sum())
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    # Auditoria de perfis com mesmas features mas alvos divergentes (mantidos por representarem incerteza real)
    conflicting_groups = (
        df.groupby(RAW_FEATURE_COLS)[TARGET_COL].nunique()
    )
    conflicting_profiles = int((conflicting_groups > 1).sum())

    report["deduplication"] = {
        "rows_before": rows_before_dedup,
        "exact_duplicates_removed": exact_duplicates,
        "rows_after": int(len(df)),
        "conflicting_target_profiles_retained": conflicting_profiles,
    }

    # 5. Garantia de tipos numéricos consistentes
    int_cols = ["SEX", "EDUCATION", "MARRIAGE", "AGE", TARGET_COL] + PAY_STATUS_COLS
    float_cols = ["LIMIT_BAL"] + BILL_AMT_COLS + PAY_AMT_COLS
    for col in int_cols:
        df[col] = df[col].astype(int)
    for col in float_cols:
        df[col] = df[col].astype(float)

    # 6. Auditoria de valores negativos em BILL_AMT (crédito/pagamento excedente - mantidos)
    negative_bill_rows = int((df[BILL_AMT_COLS] < 0).any(axis=1).sum())
    report["domain_checks"] = {
        "rows_with_negative_bill_amt_retained": negative_bill_rows,
        "limit_bal_min": float(df["LIMIT_BAL"].min()),
        "limit_bal_max": float(df["LIMIT_BAL"].max()),
        "age_min": int(df["AGE"].min()),
        "age_max": int(df["AGE"].max()),
        "pay_status_min": int(df[PAY_STATUS_COLS].min().min()),
        "pay_status_max": int(df[PAY_STATUS_COLS].max().max()),
        "pay_amt_negative_count": int((df[PAY_AMT_COLS] < 0).sum().sum()),
    }

    # Garantir ordenação padronizada das colunas
    df = df[RAW_FEATURE_COLS + [TARGET_COL]]

    # 7. Distribuição da variável-alvo após tratamento
    target_counts = df[TARGET_COL].value_counts().sort_index()
    report["processed_shape"] = [int(df.shape[0]), int(df.shape[1])]
    report["target_distribution"] = {
        "class_0_adimplente": int(target_counts.get(0, 0)),
        "class_1_inadimplente": int(target_counts.get(1, 0)),
        "default_rate": round(float(df[TARGET_COL].mean()), 6),
    }

    return df, report


def split_and_save(
    df_clean: pd.DataFrame,
    report: dict[str, Any],
    outputs_dir: Path = DATA_OUTPUTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Salva o dataset tratado, realiza divisão estratificada treino/teste e persiste o relatório."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df_train, df_test = train_test_split(
        df_clean,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df_clean[TARGET_COL],
    )
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    report["split"] = {
        "strategy": "stratified_holdout",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(df_train)),
        "test_rows": int(len(df_test)),
        "train_default_rate": round(float(df_train[TARGET_COL].mean()), 6),
        "test_default_rate": round(float(df_test[TARGET_COL].mean()), 6),
    }

    processed_path = outputs_dir / PROCESSED_DATA_PATH.name
    train_path = outputs_dir / TRAIN_DATA_PATH.name
    test_path = outputs_dir / TEST_DATA_PATH.name
    quality_report_path = outputs_dir / QUALITY_REPORT_PATH.name

    df_clean.to_csv(processed_path, index=False)
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)

    with open(quality_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return df_train, df_test


def run_etl(
    raw_path: Path = RAW_DATA_PATH,
    outputs_dir: Path = DATA_OUTPUTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Executa o fluxo completo de ETL (Extract -> Transform -> Load)."""
    df_raw = extract_raw_data(path=raw_path)
    df_clean, report = clean_and_transform(df_raw)
    df_train, df_test = split_and_save(df_clean, report, outputs_dir=outputs_dir)
    return df_clean, df_train, df_test, report
