"""Análise Exploratória de Dados (EDA) para o conjunto de dados de crédito UCI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Backend não-interativo para geração segura em scripts

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from pipeline_dados.config import (
    BILL_AMT_COLS,
    DATA_FIGURES_DIR,
    DATA_OUTPUTS_DIR,
    EDUCATION_LABELS,
    MARRIAGE_LABELS,
    PAY_AMT_COLS,
    PAY_STATUS_COLS,
    SEX_LABELS,
    TARGET_COL,
)

sns.set_theme(style="whitegrid", palette="deep")


def generate_eda(
    df: pd.DataFrame,
    figures_dir: Path = DATA_FIGURES_DIR,
    outputs_dir: Path = DATA_OUTPUTS_DIR,
) -> dict[str, Any]:
    """Gera gráficos e estatísticas resumidas da Análise Exploratória de Dados."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}

    # 1. Distribuição da variável-alvo
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COL].value_counts().sort_index()
    pcts = counts / len(df) * 100
    bars = ax.bar(
        ["Adimplente (0)", "Inadimplente (1)"],
        counts.values,
        color=["#2E86AB", "#D64550"],
        edgecolor="black",
        alpha=0.9,
    )
    for bar, count, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 350,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Distribuição da Variável-Alvo (Inadimplência no Próximo Mês)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Quantidade de Clientes")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(figures_dir / "01_distribuicao_alvo.png", dpi=150)
    plt.close(fig)

    # 2. Taxa de inadimplência por variáveis demográficas (SEX, EDUCATION, MARRIAGE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    demo_specs = [
        ("SEX", SEX_LABELS, "Sexo"),
        ("EDUCATION", EDUCATION_LABELS, "Escolaridade"),
        ("MARRIAGE", MARRIAGE_LABELS, "Estado Civil"),
    ]
    demo_rates: dict[str, dict[str, float]] = {}
    for ax, (col, label_map, title) in zip(axes, demo_specs):
        grouped = df.groupby(col)[TARGET_COL].agg(["mean", "count"]).reset_index()
        grouped["label"] = grouped[col].map(label_map)
        demo_rates[col] = {
            row["label"]: round(float(row["mean"]) * 100, 2)
            for _, row in grouped.iterrows()
        }
        bars = ax.bar(grouped["label"], grouped["mean"] * 100, color="#3B7EA1", edgecolor="black", alpha=0.88)
        ax.axhline(df[TARGET_COL].mean() * 100, color="#D64550", linestyle="--", linewidth=1.2, label="Média geral")
        for bar, (_, row) in zip(bars, grouped.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.6,
                f"{row['mean']*100:.1f}%\n(n={int(row['count'])})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_title(f"Inadimplência por {title}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Taxa de Inadimplência (%)")
        ax.set_ylim(0, max(grouped["mean"] * 100) * 1.28)
        ax.tick_params(axis="x", rotation=15)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "02_inadimplencia_demograficas.png", dpi=150)
    plt.close(fig)
    summary["default_rate_by_demographics_pct"] = demo_rates

    # 3. Taxa de inadimplência por status de pagamento no mês mais recente (PAY_1)
    fig, ax = plt.subplots(figsize=(10, 5))
    pay1_stats = df.groupby("PAY_1")[TARGET_COL].agg(["mean", "count"]).reset_index()
    colors = ["#2E86AB" if v <= 0 else "#D64550" for v in pay1_stats["PAY_1"]]
    bars = ax.bar(pay1_stats["PAY_1"].astype(str), pay1_stats["mean"] * 100, color=colors, edgecolor="black")
    ax.axhline(df[TARGET_COL].mean() * 100, color="#333333", linestyle="--", linewidth=1.2, label="Média geral (22,1%)")
    for bar, (_, row) in zip(bars, pay1_stats.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{row['mean']*100:.1f}%\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_title("Taxa de Inadimplência por Status de Pagamento Mais Recente (PAY_1)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Status PAY_1 (-2: Sem consumo | -1: Pago integral | 0: Rotativo em dia | >=1: Meses de atraso)")
    ax.set_ylabel("Taxa de Inadimplência (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "03_inadimplencia_por_pay1.png", dpi=150)
    plt.close(fig)
    summary["default_rate_by_pay1_pct"] = {
        str(int(row["PAY_1"])): {"default_rate_pct": round(float(row["mean"]) * 100, 2), "count": int(row["count"])}
        for _, row in pay1_stats.iterrows()
    }

    # 4. Distribuição de Limite de Crédito (LIMIT_BAL) e Idade (AGE) por classe
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for label_val, name, color in [(0, "Adimplente", "#2E86AB"), (1, "Inadimplente", "#D64550")]:
        subset = df[df[TARGET_COL] == label_val]
        sns.kdeplot(subset["LIMIT_BAL"] / 1000, ax=axes[0], label=name, fill=True, alpha=0.35, color=color)
        sns.kdeplot(subset["AGE"], ax=axes[1], label=name, fill=True, alpha=0.35, color=color)
    axes[0].set_title("Distribuição do Limite de Crédito por Classe", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Limite de Crédito (milhares de NT$)")
    axes[0].set_ylabel("Densidade")
    axes[0].legend()

    axes[1].set_title("Distribuição de Idade por Classe", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Idade (anos)")
    axes[1].set_ylabel("Densidade")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "04_distribuicao_limite_idade.png", dpi=150)
    plt.close(fig)

    # 5. Mapa de calor de correlações com a variável-alvo e entre atributos
    corr_matrix = df.corr(numeric_only=True)
    target_corr = corr_matrix[TARGET_COL].drop(TARGET_COL).sort_values(key=lambda s: s.abs(), ascending=False)
    summary["top_correlations_with_target"] = {
        col: round(float(val), 4) for col, val in target_corr.head(12).items()
    }

    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Matriz de Correlação de Pearson (Features Tratadas e Alvo)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_matriz_correlacao.png", dpi=150)
    plt.close(fig)

    # 6. Top correlações com a variável-alvo (gráfico de barras horizontais)
    fig, ax = plt.subplots(figsize=(9, 6))
    top_15 = target_corr.head(15).sort_values()
    bar_colors = ["#D64550" if v > 0 else "#2E86AB" for v in top_15.values]
    ax.barh(top_15.index, top_15.values, color=bar_colors, edgecolor="black", alpha=0.88)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top 15 Atributos por Correlação com Inadimplência", fontsize=12, fontweight="bold")
    ax.set_xlabel("Correlação de Pearson com 'default'")
    fig.tight_layout()
    fig.savefig(figures_dir / "06_correlacao_alvo.png", dpi=150)
    plt.close(fig)

    # Estatísticas descritivas chave
    summary["numeric_summary_by_target"] = {
        col: {
            "adimplente_median": round(float(df.loc[df[TARGET_COL] == 0, col].median()), 2),
            "inadimplente_median": round(float(df.loc[df[TARGET_COL] == 1, col].median()), 2),
            "adimplente_mean": round(float(df.loc[df[TARGET_COL] == 0, col].mean()), 2),
            "inadimplente_mean": round(float(df.loc[df[TARGET_COL] == 1, col].mean()), 2),
        }
        for col in ["LIMIT_BAL", "AGE", "PAY_1", "BILL_AMT1", "PAY_AMT1"]
    }

    # Resumo de taxa de inadimplência por quantidade de meses em atraso (6 meses)
    num_delay_months = (df[PAY_STATUS_COLS] > 0).sum(axis=1)
    delay_summary = df.groupby(num_delay_months)[TARGET_COL].agg(["mean", "count"])
    summary["default_rate_by_num_delayed_months_pct"] = {
        str(int(idx)): {"default_rate_pct": round(float(row["mean"]) * 100, 2), "count": int(row["count"])}
        for idx, row in delay_summary.iterrows()
    }

    eda_summary_path = outputs_dir / "eda_summary.json"
    with open(eda_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
