"""Engenharia de atributos e pré-processamento encapsulados em Pipeline scikit-learn.

Ao manter a engenharia de atributos dentro do Pipeline serializado, garantimos
consistência absoluta entre treinamento e inferência em produção (zero training-serving skew).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pipeline_dados.config import (
    BILL_AMT_COLS,
    CATEGORICAL_COLS,
    EDUCATION_VALID_MAP,
    MARRIAGE_VALID_MAP,
    NUMERIC_BASE_COLS,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    RAW_FEATURE_COLS,
)

ENGINEERED_FEATURE_COLS = [
    "UTIL_1",
    "UTIL_MEAN",
    "UTIL_MAX",
    "UTIL_TREND",
    "BILL_MEAN",
    "BILL_STD",
    "PAY_MEAN",
    "PAY_TOTAL",
    "PAY_TO_LIMIT_MEAN",
    "PAY_TO_BILL_1",
    "TOTAL_PAY_TO_BILL",
    "MAX_PAY_DELAY",
    "MIN_PAY_STATUS",
    "MEAN_PAY_STATUS",
    "NUM_DELAY_MONTHS",
    "NUM_SEVERE_DELAY_MONTHS",
    "PAY_DELAY_TREND",
    "ZERO_BILL_MONTHS",
]

ALL_NUMERIC_COLS = NUMERIC_BASE_COLS + ENGINEERED_FEATURE_COLS


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformador determinístico que gera features financeiras e comportamentais de risco."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CreditFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            df = pd.DataFrame(X, columns=RAW_FEATURE_COLS)
        else:
            df = X[RAW_FEATURE_COLS].copy()

        # Garante consolidação defensiva de categorias mesmo em chamadas diretas ao modelo
        df["EDUCATION"] = df["EDUCATION"].map(EDUCATION_VALID_MAP).fillna(4).astype(int)
        df["MARRIAGE"] = df["MARRIAGE"].map(MARRIAGE_VALID_MAP).fillna(3).astype(int)
        df["SEX"] = df["SEX"].astype(int)

        limit_safe = np.maximum(df["LIMIT_BAL"].to_numpy(dtype=float), 1.0)
        bills = df[BILL_AMT_COLS].to_numpy(dtype=float)
        pays = df[PAY_AMT_COLS].to_numpy(dtype=float)
        pay_status = df[PAY_STATUS_COLS].to_numpy(dtype=float)

        bill_mean = bills.mean(axis=1)
        bill_max = bills.max(axis=1)
        bill_std = bills.std(axis=1)
        pay_mean = pays.mean(axis=1)
        pay_total = pays.sum(axis=1)

        # Razão de pagamento sobre fatura (protegida contra divisão por zero, sem warnings)
        bill1_pos = np.maximum(bills[:, 0], 0.0)
        ratio_1 = np.divide(
            pays[:, 0],
            bill1_pos,
            out=np.where(pays[:, 0] > 0.0, 1.0, 0.0),
            where=bill1_pos > 0.0,
        )
        pay_to_bill_1 = np.clip(ratio_1, 0.0, 5.0)

        total_bill_pos = np.maximum(bills, 0.0).sum(axis=1)
        ratio_total = np.divide(
            pay_total,
            total_bill_pos,
            out=np.where(pay_total > 0.0, 1.0, 0.0),
            where=total_bill_pos > 0.0,
        )
        total_pay_to_bill = np.clip(ratio_total, 0.0, 5.0)

        df["UTIL_1"] = bills[:, 0] / limit_safe
        df["UTIL_MEAN"] = bill_mean / limit_safe
        df["UTIL_MAX"] = bill_max / limit_safe
        df["UTIL_TREND"] = (bills[:, 0] - bills[:, 5]) / limit_safe
        df["BILL_MEAN"] = bill_mean
        df["BILL_STD"] = bill_std
        df["PAY_MEAN"] = pay_mean
        df["PAY_TOTAL"] = pay_total
        df["PAY_TO_LIMIT_MEAN"] = pay_mean / limit_safe
        df["PAY_TO_BILL_1"] = pay_to_bill_1
        df["TOTAL_PAY_TO_BILL"] = total_pay_to_bill
        df["MAX_PAY_DELAY"] = pay_status.max(axis=1)
        df["MIN_PAY_STATUS"] = pay_status.min(axis=1)
        df["MEAN_PAY_STATUS"] = pay_status.mean(axis=1)
        df["NUM_DELAY_MONTHS"] = (pay_status > 0).sum(axis=1).astype(float)
        df["NUM_SEVERE_DELAY_MONTHS"] = (pay_status >= 2).sum(axis=1).astype(float)
        df["PAY_DELAY_TREND"] = pay_status[:, 0] - pay_status[:, 5]
        df["ZERO_BILL_MONTHS"] = (bills == 0).sum(axis=1).astype(float)

        return df

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS, dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Constroi o pré-processador de colunas numéricas e categóricas."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_model_pipeline(classifier: BaseEstimator) -> Pipeline:
    """Encapsula engenharia de atributos, pré-processamento e classificador em um único Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def get_transformed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Retorna os nomes finais das features após o ColumnTransformer."""
    preprocessor: ColumnTransformer = fitted_pipeline.named_steps["preprocessor"]
    return [str(name) for name in preprocessor.get_feature_names_out()]
