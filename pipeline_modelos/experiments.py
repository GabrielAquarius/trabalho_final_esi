"""Experimentos comparativos com métodos candidatos em Validação Cruzada Estratificada."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from pipeline_dados.config import RANDOM_STATE, RAW_FEATURE_COLS, TARGET_COL, TRAIN_DATA_PATH
from pipeline_modelos.features import build_model_pipeline

MODELS_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
MODEL_FIGURES_DIR = ARTIFACTS_DIR / "figures"
EXPERIMENT_CSV_PATH = ARTIFACTS_DIR / "experiment_results.csv"
EXPERIMENT_JSON_PATH = ARTIFACTS_DIR / "experiment_results.json"

sns.set_theme(style="whitegrid")


def get_candidate_models(scale_pos_weight: float) -> dict[str, Any]:
    """Define os 6 métodos candidatos para comparação justa na mesma validação cruzada."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            min_child_samples=30,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def _plot_cv_comparison(results_df: pd.DataFrame, output_path: Path) -> None:
    """Gera gráfico comparativo de ROC-AUC, PR-AUC e F1-Score entre candidatos."""
    plot_df = results_df.sort_values("roc_auc_mean", ascending=True)
    y_pos = np.arange(len(plot_df))
    height = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(y_pos + height, plot_df["roc_auc_mean"], height=height, label="ROC-AUC", color="#2E86AB", edgecolor="black")
    ax.barh(y_pos, plot_df["pr_auc_mean"], height=height, label="PR-AUC (Avg Precision)", color="#F18F01", edgecolor="black")
    ax.barh(y_pos - height, plot_df["f1_mean"], height=height, label="F1-Score", color="#C73E1D", edgecolor="black")

    for i, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(row["roc_auc_mean"] + 0.006, i + height, f"{row['roc_auc_mean']:.4f}", va="center", fontsize=8.5, fontweight="bold")
        ax.text(row["pr_auc_mean"] + 0.006, i, f"{row['pr_auc_mean']:.4f}", va="center", fontsize=8.5)
        ax.text(row["f1_mean"] + 0.006, i - height, f"{row['f1_mean']:.4f}", va="center", fontsize=8.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"], fontsize=10, fontweight="bold")
    ax.set_xlim(0, 0.92)
    ax.set_xlabel("Pontuação Média (Validação Cruzada Estratificada 5-Fold)")
    ax.set_title("Comparação dos Modelos Candidatos — Métricas Principais (CV 5-Fold)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_experiments(train_path: Path = TRAIN_DATA_PATH, n_splits: int = 5) -> pd.DataFrame:
    """Executa experimentos com os métodos candidatos exclusivamente na base de treino."""
    if not train_path.exists():
        raise FileNotFoundError(
            f"Base de treino não encontrada em {train_path}. Execute primeiro pipeline_dados/run_pipeline.py."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(train_path)
    X_train = df_train[RAW_FEATURE_COLS]
    y_train = df_train[TARGET_COL].astype(int)

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "accuracy": "accuracy",
    }

    candidates = get_candidate_models(scale_pos_weight=scale_pos_weight)
    records: list[dict[str, Any]] = []

    for name, estimator in candidates.items():
        print(f"[EXP] Avaliando candidato: {name:<22} ...", end=" ", flush=True)
        pipeline = build_model_pipeline(estimator)
        t0 = time.perf_counter()
        cv_res = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        elapsed = time.perf_counter() - t0

        row = {
            "model": name,
            "roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 5),
            "roc_auc_std": round(float(np.std(cv_res["test_roc_auc"])), 5),
            "pr_auc_mean": round(float(np.mean(cv_res["test_pr_auc"])), 5),
            "pr_auc_std": round(float(np.std(cv_res["test_pr_auc"])), 5),
            "f1_mean": round(float(np.mean(cv_res["test_f1"])), 5),
            "f1_std": round(float(np.std(cv_res["test_f1"])), 5),
            "precision_mean": round(float(np.mean(cv_res["test_precision"])), 5),
            "recall_mean": round(float(np.mean(cv_res["test_recall"])), 5),
            "accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 5),
            "cv_duration_sec": round(elapsed, 2),
        }
        records.append(row)
        print(
            f"ROC-AUC={row['roc_auc_mean']:.4f} (+/-{row['roc_auc_std']:.4f}) | "
            f"PR-AUC={row['pr_auc_mean']:.4f} | F1={row['f1_mean']:.4f} ({elapsed:.1f}s)"
        )

    results_df = pd.DataFrame(records).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    results_df.to_csv(EXPERIMENT_CSV_PATH, index=False)

    with open(EXPERIMENT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cv_folds": n_splits,
                "primary_selection_metric": "roc_auc_mean",
                "train_samples": int(len(df_train)),
                "scale_pos_weight": round(float(scale_pos_weight), 4),
                "ranking": results_df.to_dict(orient="records"),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    _plot_cv_comparison(results_df, MODEL_FIGURES_DIR / "01_comparacao_modelos_cv.png")
    return results_df
