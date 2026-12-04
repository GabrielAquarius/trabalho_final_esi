"""Script principal do Módulo de Pipeline de Modelos (Etapa 2).

Executa:
1. Experimentos comparativos entre 6 modelos candidatos (Validação Cruzada Estratificada 5-fold)
2. Seleção automática do método líder por ROC-AUC e otimização de hiperparâmetros
3. Calibração de limiar de decisão via out-of-fold no treino
4. Treinamento do modelo campeão, avaliação no conjunto de teste hold-out e exportação do binário (.joblib)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_modelos.experiments import (
    EXPERIMENT_CSV_PATH,
    MODEL_FIGURES_DIR,
    run_experiments,
)
from pipeline_modelos.train_champion import (
    CHAMPION_MODEL_PATH,
    MODEL_METADATA_PATH,
    train_and_export_champion,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa o Módulo de Pipeline de Modelos (Etapa 2).")
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Reaproveita o ranking salvo em artifacts/experiment_results.csv e executa apenas o treino do campeão.",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("ETAPA 2 - MÓDULO DE PIPELINE DE MODELOS (EXPERIMENTOS + CAMPEÃO)")
    print("=" * 72)

    if args.skip_experiments and EXPERIMENT_CSV_PATH.exists():
        results_df = pd.read_csv(EXPERIMENT_CSV_PATH)
        print(f"[INFO] Reaproveitando resultados de experimentos de {EXPERIMENT_CSV_PATH}")
    else:
        results_df = run_experiments()

    champion_name = str(results_df.iloc[0]["model"])

    print("\n[RANKING CV 5-FOLD]")
    print(results_df[["model", "roc_auc_mean", "pr_auc_mean", "f1_mean", "recall_mean", "precision_mean"]].to_string(index=False))
    print(f"\n>>> Método líder selecionado para tuning: {champion_name}", flush=True)

    metadata = train_and_export_champion(champion_name=champion_name, n_iter=12, tuning_cv_splits=3, oof_cv_splits=5)
    test_opt = metadata["holdout_test_metrics_at_optimal_threshold"]
    test_050 = metadata["holdout_test_metrics_at_default_050"]

    print("\n[AVALIAÇÃO DO MODELO CAMPEÃO NO HOLD-OUT (TESTE)]")
    print(f"  - Modelo Campeão     : {metadata['model_name']}")
    print(f"  - ROC-AUC            : {test_opt['roc_auc']:.5f}")
    print(f"  - PR-AUC             : {test_opt['pr_auc']:.5f}")
    print(f"  - Threshold Ótimo    : {metadata['optimal_threshold']:.4f}")
    print(
        f"  - Métricas (thr={metadata['optimal_threshold']:.2f}): "
        f"F1={test_opt['f1_score']:.4f} | Precision={test_opt['precision']:.4f} | "
        f"Recall={test_opt['recall']:.4f} | Accuracy={test_opt['accuracy']:.4f}"
    )
    print(
        f"  - Métricas (thr=0.50): "
        f"F1={test_050['f1_score']:.4f} | Precision={test_050['precision']:.4f} | "
        f"Recall={test_050['recall']:.4f} | Accuracy={test_050['accuracy']:.4f}"
    )

    print("\n[ARTEFATOS GERADOS]")
    print(f"  - Binário do modelo  : {CHAMPION_MODEL_PATH} ({metadata['binary_size_kb']:.1f} KB)")
    print(f"  - Metadados          : {MODEL_METADATA_PATH}")
    print(f"  - Resultados CV      : {EXPERIMENT_CSV_PATH}")
    print(f"  - Gráficos avaliação : {MODEL_FIGURES_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
