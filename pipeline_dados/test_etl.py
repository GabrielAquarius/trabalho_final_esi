"""Testes automatizados do Módulo de Pipeline de Dados (ETL)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_dados.config import (
    PROCESSED_DATA_PATH,
    QUALITY_REPORT_PATH,
    RAW_FEATURE_COLS,
    TARGET_COL,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from pipeline_dados.etl import clean_and_transform, extract_raw_data, split_and_save


def test_clean_and_transform_invariants() -> None:
    df_raw = extract_raw_data()
    df_clean, report = clean_and_transform(df_raw)

    assert "ID" not in df_clean.columns
    assert list(df_clean.columns) == RAW_FEATURE_COLS + [TARGET_COL]
    assert df_clean.isna().sum().sum() == 0
    assert set(df_clean["EDUCATION"].unique()).issubset({1, 2, 3, 4})
    assert set(df_clean["MARRIAGE"].unique()).issubset({1, 2, 3})
    assert int(df_clean.duplicated().sum()) == 0
    assert report["deduplication"]["exact_duplicates_removed"] == 35


def test_saved_splits_stratification() -> None:
    df_clean = pd.read_csv(PROCESSED_DATA_PATH)
    df_train = pd.read_csv(TRAIN_DATA_PATH)
    df_test = pd.read_csv(TEST_DATA_PATH)

    assert len(df_train) + len(df_test) == len(df_clean)
    assert abs(df_train[TARGET_COL].mean() - df_test[TARGET_COL].mean()) < 0.005


def test_split_and_save_uses_custom_outputs_dir(tmp_path: Path) -> None:
    df_clean = pd.read_csv(PROCESSED_DATA_PATH).head(100).copy()
    report: dict[str, object] = {}

    df_train, df_test = split_and_save(df_clean, report, outputs_dir=tmp_path)

    assert (tmp_path / PROCESSED_DATA_PATH.name).exists()
    assert (tmp_path / TRAIN_DATA_PATH.name).exists()
    assert (tmp_path / TEST_DATA_PATH.name).exists()
    assert (tmp_path / QUALITY_REPORT_PATH.name).exists()
    assert len(df_train) == 80
    assert len(df_test) == 20
