"""Script principal do Módulo de Pipeline de Dados (Etapa 1).

Executa:
1. Extração do arquivo bruto UCI_Credit_Card.csv
2. Limpeza, tratamento, consolidação de categorias e remoção de duplicatas exatas
3. Divisão estratificada em treino (80%) e teste hold-out (20%)
4. Análise Exploratória de Dados (EDA) com geração de gráficos e sumários
"""

from __future__ import annotations

import sys
from pathlib import Path

# Garante importações absolutas mesmo executando o script diretamente
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_dados.config import (
    DATA_FIGURES_DIR,
    PROCESSED_DATA_PATH,
    QUALITY_REPORT_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from pipeline_dados.eda import generate_eda
from pipeline_dados.etl import run_etl


def main() -> None:
    print("=" * 72)
    print("ETAPA 1 - MÓDULO DE PIPELINE DE DADOS (ETL + EDA)")
    print("=" * 72)

    df_clean, df_train, df_test, report = run_etl()

    print(f"[ETL] Registros brutos carregados      : {report['raw_shape'][0]:,} x {report['raw_shape'][1]}")
    print(f"[ETL] Duplicatas exatas removidas      : {report['deduplication']['exact_duplicates_removed']}")
    print(f"[ETL] EDUCATION consolidados (0,5,6->4): {report['categorical_consolidation']['EDUCATION']['affected_rows']}")
    print(f"[ETL] MARRIAGE consolidados (0->3)     : {report['categorical_consolidation']['MARRIAGE']['affected_rows']}")
    print(f"[ETL] Registros tratados finais        : {report['processed_shape'][0]:,} x {report['processed_shape'][1]}")
    print(f"[ETL] Taxa de inadimplência geral      : {report['target_distribution']['default_rate']*100:.2f}%")
    print(f"[ETL] Treino (estratificado 80%)       : {len(df_train):,} registros ({report['split']['train_default_rate']*100:.2f}% inadimplentes)")
    print(f"[ETL] Teste hold-out (20%)             : {len(df_test):,} registros ({report['split']['test_default_rate']*100:.2f}% inadimplentes)")

    eda_summary = generate_eda(df_clean)
    top_corrs = list(eda_summary["top_correlations_with_target"].items())[:5]
    print("\n[EDA] Top 5 correlações com a variável-alvo ('default'):")
    for col, val in top_corrs:
        print(f"      - {col:<12}: {val:+.4f}")

    print("\n[SAÍDAS GERADAS]")
    print(f"  - Dataset tratado : {PROCESSED_DATA_PATH}")
    print(f"  - Base de treino  : {TRAIN_DATA_PATH}")
    print(f"  - Base de teste   : {TEST_DATA_PATH}")
    print(f"  - Relatório ETL   : {QUALITY_REPORT_PATH}")
    print(f"  - Gráficos EDA    : {DATA_FIGURES_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
