"""Otimização de hiperparâmetros, calibração de limiar, treino do campeão e geração do binário."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from pipeline_dados.config import (
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    TARGET_COL,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from pipeline_modelos.experiments import ARTIFACTS_DIR, MODEL_FIGURES_DIR
from pipeline_modelos.features import build_model_pipeline, get_transformed_feature_names

CHAMPION_MODEL_PATH = ARTIFACTS_DIR / "modelo_campeao.joblib"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

sns.set_theme(style="whitegrid")


def _get_tuning_space(model_name: str, scale_pos_weight: float) -> tuple[Any, dict[str, list[Any]]]:
    """Retorna o estimador base e espaço de busca para RandomizedSearchCV do candidato líder."""
    if model_name == "LightGBM":
        base = LGBMClassifier(
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
        grid = {
            "classifier__n_estimators": [200, 300, 400, 500],
            "classifier__learning_rate": [0.02, 0.03, 0.05, 0.07],
            "classifier__num_leaves": [15, 23, 31, 47],
            "classifier__max_depth": [-1, 5, 7, 9],
            "classifier__min_child_samples": [20, 35, 50, 80],
            "classifier__subsample": [0.75, 0.85, 1.0],
            "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "classifier__reg_alpha": [0.0, 0.1, 1.0, 2.0],
            "classifier__reg_lambda": [0.0, 1.0, 5.0],
        }
        return base, grid

    if model_name == "XGBoost":
        base = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        grid = {
            "classifier__n_estimators": [200, 300, 400],
            "classifier__learning_rate": [0.02, 0.03, 0.05, 0.07],
            "classifier__max_depth": [3, 4, 5, 6],
            "classifier__min_child_weight": [3, 5, 10, 15],
            "classifier__subsample": [0.75, 0.85, 1.0],
            "classifier__colsample_bytree": [0.7, 0.8, 0.9],
            "classifier__reg_alpha": [0.0, 0.5, 1.0],
            "classifier__reg_lambda": [1.0, 3.0, 5.0],
        }
        return base, grid

    if model_name == "HistGradientBoosting":
        base = HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=RANDOM_STATE,
        )
        grid = {
            "classifier__max_iter": [150, 250, 350],
            "classifier__learning_rate": [0.02, 0.04, 0.06, 0.08],
            "classifier__max_leaf_nodes": [15, 23, 31, 45],
            "classifier__min_samples_leaf": [20, 35, 50, 80],
            "classifier__l2_regularization": [0.0, 0.5, 1.0, 5.0],
        }
        return base, grid

    if model_name == "RandomForest":
        base = RandomForestClassifier(
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        grid = {
            "classifier__n_estimators": [250, 400],
            "classifier__max_depth": [8, 12, 16, None],
            "classifier__min_samples_leaf": [5, 10, 20],
            "classifier__max_features": ["sqrt", "log2", 0.5],
        }
        return base, grid

    if model_name == "DecisionTree":
        base = DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)
        grid = {
            "classifier__max_depth": [5, 7, 9, 11],
            "classifier__min_samples_leaf": [15, 30, 50],
        }
        return base, grid

    base = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    grid = {"classifier__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]}
    return base, grid


def _find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Encontra o limiar de decisão que maximiza o F1-Score via probabilidades out-of-fold."""
    thresholds = np.linspace(0.20, 0.80, 121)
    rows = []
    for thr in thresholds:
        preds = (y_proba >= thr).astype(int)
        rows.append(
            {
                "threshold": float(thr),
                "f1": float(f1_score(y_true, preds, zero_division=0)),
                "precision": float(precision_score(y_true, preds, zero_division=0)),
                "recall": float(recall_score(y_true, preds, zero_division=0)),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["f1"].idxmax())
    best_threshold = round(float(curve_df.loc[best_idx, "threshold"]), 4)
    return best_threshold, curve_df


def _compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> dict[str, Any]:
    """Calcula conjunto completo de métricas de classificação para um dado limiar."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 5),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 5),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def _generate_evaluation_plots(
    champion_name: str,
    fitted_pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_test_proba: np.ndarray,
    optimal_threshold: float,
    threshold_df: pd.DataFrame,
    figures_dir: Path,
) -> list[dict[str, Any]]:
    """Gera gráficos de avaliação do modelo campeão no hold-out e retorna top importâncias."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    roc_val = roc_auc_score(y_test, y_test_proba)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(fpr, tpr, color="#2E86AB", lw=2.2, label=f"{champion_name} (ROC-AUC = {roc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Classificador Aleatório (0.5000)")
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
    ax.set_title(f"Curva ROC — Modelo Campeão ({champion_name}) no Hold-out", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(figures_dir / "02_curva_roc_campeao.png", dpi=150)
    plt.close(fig)

    # 2. Curva Precision-Recall
    prec, rec, _ = precision_recall_curve(y_test, y_test_proba)
    pr_val = average_precision_score(y_test, y_test_proba)
    baseline = float(y_test.mean())
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(rec, prec, color="#F18F01", lw=2.2, label=f"{champion_name} (PR-AUC = {pr_val:.4f})")
    ax.axhline(baseline, color="gray", lw=1.2, linestyle="--", label=f"Baseline Inadimplência ({baseline:.4f})")
    ax.set_xlabel("Recall (Sensibilidade)")
    ax.set_ylabel("Precision (Precisão)")
    ax.set_title(f"Curva Precision-Recall — Modelo Campeão ({champion_name})", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(figures_dir / "03_curva_pr_campeao.png", dpi=150)
    plt.close(fig)

    # 3. Matriz de Confusão (threshold ótimo)
    y_pred_opt = (y_test_proba >= optimal_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_opt)
    cm_pct = cm / cm.sum() * 100
    annot = np.array(
        [
            [f"{cm[0, 0]:,}\n({cm_pct[0, 0]:.1f}%)", f"{cm[0, 1]:,}\n({cm_pct[0, 1]:.1f}%)"],
            [f"{cm[1, 0]:,}\n({cm_pct[1, 0]:.1f}%)", f"{cm[1, 1]:,}\n({cm_pct[1, 1]:.1f}%)"],
        ]
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Previsto: Adimplente (0)", "Previsto: Inadimplente (1)"],
        yticklabels=["Real: Adimplente (0)", "Real: Inadimplente (1)"],
        ax=ax,
    )
    ax.set_title(
        f"Matriz de Confusão no Hold-out — {champion_name} (Threshold = {optimal_threshold:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "04_matriz_confusao_campeao.png", dpi=150)
    plt.close(fig)

    # 4. Análise de Threshold (OOF no Treino)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_df["threshold"], threshold_df["f1"], label="F1-Score", lw=2.2, color="#C73E1D")
    ax.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision", lw=1.8, color="#2E86AB")
    ax.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall", lw=1.8, color="#2A9D8F")
    ax.axvline(optimal_threshold, color="black", linestyle="--", lw=1.4, label=f"Threshold ótimo = {optimal_threshold:.2f}")
    ax.set_xlabel("Limiar de Probabilidade (Threshold)")
    ax.set_ylabel("Pontuação")
    ax.set_title("Otimização de Limiar de Decisão (Probabilidades Out-of-Fold no Treino)", fontsize=11.5, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "06_analise_threshold.png", dpi=150)
    plt.close(fig)

    # 5. Importância das Features
    clf = fitted_pipeline.named_steps["classifier"]
    feat_names = get_transformed_feature_names(fitted_pipeline)

    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
        imp_method = "model_feature_importances"
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_).ravel())
        imp_method = "abs_coefficients"
    else:
        perm = permutation_importance(
            fitted_pipeline,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        importances = perm.importances_mean
        feat_names = list(X_test.columns)
        imp_method = "permutation_importance"

    if importances.sum() > 0:
        importances_norm = importances / importances.sum()
    else:
        importances_norm = importances

    imp_df = (
        pd.DataFrame({"feature": feat_names, "importance": importances_norm})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    top_15 = imp_df.head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.barh(top_15["feature"], top_15["importance"] * 100, color="#2E86AB", edgecolor="black", alpha=0.9)
    ax.set_xlabel("Importância Relativa (%)")
    ax.set_title(f"Top 15 Features Mais Importantes — {champion_name} ({imp_method})", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_importancia_features_campeao.png", dpi=150)
    plt.close(fig)

    return [
        {"feature": row["feature"], "relative_importance": round(float(row["importance"]), 5)}
        for _, row in imp_df.head(15).iterrows()
    ]


def train_and_export_champion(
    champion_name: str,
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
    n_iter: int = 12,
    tuning_cv_splits: int = 3,
    oof_cv_splits: int = 5,
) -> dict[str, Any]:
    """Executa tuning do candidato vencedor, treina o campeão, avalia no hold-out e gera binário."""
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    X_train = df_train[RAW_FEATURE_COLS]
    y_train = df_train[TARGET_COL].astype(int).to_numpy()
    X_test = df_test[RAW_FEATURE_COLS]
    y_test = df_test[TARGET_COL].astype(int).to_numpy()

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    base_estimator, param_distributions = _get_tuning_space(champion_name, scale_pos_weight)
    pipeline = build_model_pipeline(base_estimator)

    tuning_cv = StratifiedKFold(n_splits=tuning_cv_splits, shuffle=True, random_state=RANDOM_STATE)
    oof_cv = StratifiedKFold(n_splits=oof_cv_splits, shuffle=True, random_state=RANDOM_STATE)

    print(
        f"\n[TUNING] Otimizando hiperparâmetros do líder '{champion_name}' "
        f"({n_iter} iterações, {tuning_cv_splits}-fold CV)...",
        flush=True,
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=tuning_cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train)

    best_pipeline = search.best_estimator_
    best_cv_roc_auc = float(search.best_score_)
    best_params = {
        k.replace("classifier__", ""): (
            int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v
        )
        for k, v in search.best_params_.items()
    }
    print(f"[TUNING] Melhor ROC-AUC em CV: {best_cv_roc_auc:.5f}", flush=True)
    print(f"[TUNING] Melhores hiperparâmetros: {best_params}", flush=True)

    # Otimização de limiar via probabilidades out-of-fold no treino (sem vazamento do teste!)
    oof_proba = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=oof_cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    optimal_threshold, threshold_df = _find_optimal_threshold(y_train, oof_proba)
    oof_metrics = _compute_metrics(y_train, oof_proba, optimal_threshold)

    # Reajuste final na base inteira de treino e avaliação rigorosa no hold-out
    best_pipeline.fit(X_train, y_train)
    y_test_proba = best_pipeline.predict_proba(X_test)[:, 1]

    test_metrics_optimal = _compute_metrics(y_test, y_test_proba, optimal_threshold)
    test_metrics_default = _compute_metrics(y_test, y_test_proba, 0.50)

    top_features = _generate_evaluation_plots(
        champion_name=champion_name,
        fitted_pipeline=best_pipeline,
        X_test=X_test,
        y_test=y_test,
        y_test_proba=y_test_proba,
        optimal_threshold=optimal_threshold,
        threshold_df=threshold_df,
        figures_dir=MODEL_FIGURES_DIR,
    )

    # Persistência do binário do modelo campeão
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, CHAMPION_MODEL_PATH, compress=3)

    metadata: dict[str, Any] = {
        "model_name": champion_name,
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "binary_path": str(CHAMPION_MODEL_PATH.relative_to(ARTIFACTS_DIR.parent.parent)).replace("\\", "/"),
        "binary_size_kb": round(CHAMPION_MODEL_PATH.stat().st_size / 1024, 2),
        "input_features": RAW_FEATURE_COLS,
        "target": TARGET_COL,
        "best_hyperparameters": best_params,
        "cv_best_roc_auc": round(best_cv_roc_auc, 5),
        "optimal_threshold": optimal_threshold,
        "oof_train_metrics_at_optimal_threshold": oof_metrics,
        "holdout_test_metrics_at_optimal_threshold": test_metrics_optimal,
        "holdout_test_metrics_at_default_050": test_metrics_default,
        "top_features": top_features,
    }

    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata
