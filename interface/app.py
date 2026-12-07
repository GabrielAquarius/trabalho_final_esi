"""Interface Web em Streamlit para Demonstração do Trabalho Final de ESI (CK0444 - UFC).

Consome a API REST (servicos/app.py) via HTTP para demonstrar:
1. Predição unitária de clientes (POST /predict)
2. Predição em lote via amostra do hold-out ou upload CSV (POST /predict/batch)
3. Painel de métricas do modelo campeão, comparativo CV e gráficos da EDA
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline_dados.config import DATA_FIGURES_DIR, RAW_FEATURE_COLS, TARGET_COL, TEST_DATA_PATH
from pipeline_modelos.experiments import EXPERIMENT_CSV_PATH, MODEL_FIGURES_DIR
from pipeline_modelos.train_champion import MODEL_METADATA_PATH

DEFAULT_API_URL = "http://127.0.0.1:8000"

PRESETS: dict[str, dict[str, Any]] = {
    "Baixo Risco (Pagador Integral)": {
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
    "Risco Moderado (1º Atraso + Alta Utilização)": {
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
    "Alto Risco (Atrasos Recorrentes)": {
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

SEX_OPTIONS = {1: "1 - Masculino", 2: "2 - Feminino"}
EDUCATION_OPTIONS = {
    1: "1 - Pós-graduação",
    2: "2 - Universidade",
    3: "3 - Ensino Médio",
    4: "4 - Outros",
}
MARRIAGE_OPTIONS = {1: "1 - Casado(a)", 2: "2 - Solteiro(a)", 3: "3 - Outros"}


def _init_form_state() -> None:
    default_preset = PRESETS["Baixo Risco (Pagador Integral)"]
    for key, val in default_preset.items():
        widget_key = f"inp_{key}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = val


def _apply_preset(preset_name: str) -> None:
    for key, val in PRESETS[preset_name].items():
        st.session_state[f"inp_{key}"] = val


def _check_api_health(api_url: str) -> tuple[bool, dict[str, Any] | str]:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/health", timeout=3.0)
        resp.raise_for_status()
        return True, resp.json()
    except Exception as exc:
        return False, str(exc)


def _fetch_model_info(api_url: str) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/model/info", timeout=4.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        if MODEL_METADATA_PATH.exists():
            meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
            return {
                "model_name": meta["model_name"],
                "model_version": meta["model_version"],
                "trained_at_utc": meta["trained_at_utc"],
                "optimal_threshold": meta["optimal_threshold"],
                "cv_best_roc_auc": meta["cv_best_roc_auc"],
                "holdout_metrics": meta["holdout_test_metrics_at_optimal_threshold"],
                "top_features": meta.get("top_features", [])[:10],
                "input_features": meta.get("input_features", []),
                "_source": "local_metadata_fallback",
            }
        return None


def _render_single_prediction_tab(api_url: str, api_online: bool) -> None:
    st.subheader("Simulador de Risco de Inadimplência (POST /predict)")
    st.caption(
        "Escolha um perfil de exemplo ou personalize os 23 atributos do cliente para consultar o modelo campeão via API."
    )

    preset_cols = st.columns(3)
    for col, preset_name in zip(preset_cols, PRESETS.keys()):
        col.button(
            preset_name,
            on_click=_apply_preset,
            args=(preset_name,),
            width="stretch",
        )

    with st.form("single_client_form"):
        st.markdown("#### 1. Perfil Demográfico e Limite de Crédito")
        c1, c2, c3, c4, c5 = st.columns(5)
        limit_bal = c1.number_input(
            "LIMIT_BAL (NT$)",
            min_value=1000.0,
            max_value=2000000.0,
            step=10000.0,
            key="inp_LIMIT_BAL",
        )
        age = c2.number_input(
            "AGE (Idade)",
            min_value=18,
            max_value=100,
            step=1,
            key="inp_AGE",
        )
        sex = c3.selectbox(
            "SEX (Sexo)",
            options=list(SEX_OPTIONS.keys()),
            format_func=lambda k: SEX_OPTIONS[k],
            key="inp_SEX",
        )
        education = c4.selectbox(
            "EDUCATION",
            options=list(EDUCATION_OPTIONS.keys()),
            format_func=lambda k: EDUCATION_OPTIONS[k],
            key="inp_EDUCATION",
        )
        marriage = c5.selectbox(
            "MARRIAGE",
            options=list(MARRIAGE_OPTIONS.keys()),
            format_func=lambda k: MARRIAGE_OPTIONS[k],
            key="inp_MARRIAGE",
        )

        st.markdown("#### 2. Status de Pagamento dos Últimos 6 Meses")
        st.caption("-2: Sem consumo | -1: Pago integral | 0: Rotativo em dia | 1 a 8: Meses de atraso")
        pay_cols = st.columns(6)
        pay_values: dict[str, int] = {}
        months = ["Set (1)", "Ago (2)", "Jul (3)", "Jun (4)", "Mai (5)", "Abr (6)"]
        for idx, (col, month_label) in enumerate(zip(pay_cols, months), start=1):
            field = f"PAY_{idx}"
            pay_values[field] = int(
                col.number_input(
                    f"{field} · {month_label}",
                    min_value=-2,
                    max_value=8,
                    step=1,
                    key=f"inp_{field}",
                )
            )

        st.markdown("#### 3. Valor das Faturas dos Últimos 6 Meses (NT$)")
        bill_cols = st.columns(6)
        bill_values: dict[str, float] = {}
        for idx, (col, month_label) in enumerate(zip(bill_cols, months), start=1):
            field = f"BILL_AMT{idx}"
            bill_values[field] = float(
                col.number_input(
                    f"{field} · {month_label}",
                    min_value=-500000.0,
                    max_value=2000000.0,
                    step=1000.0,
                    key=f"inp_{field}",
                )
            )

        st.markdown("#### 4. Valor Pago nos Últimos 6 Meses (NT$)")
        pamt_cols = st.columns(6)
        pamt_values: dict[str, float] = {}
        for idx, (col, month_label) in enumerate(zip(pamt_cols, months), start=1):
            field = f"PAY_AMT{idx}"
            pamt_values[field] = float(
                col.number_input(
                    f"{field} · {month_label}",
                    min_value=0.0,
                    max_value=2000000.0,
                    step=500.0,
                    key=f"inp_{field}",
                )
            )

        submitted = st.form_submit_button("Executar Predição via API", type="primary", width="stretch")

    if submitted:
        if not api_online:
            st.error(
                "A API FastAPI está offline. Inicie o serviço no terminal com:\n\n"
                "`.\\.venv\\Scripts\\python.exe -m uvicorn servicos.app:app --host 127.0.0.1 --port 8000`"
            )
            return

        payload: dict[str, Any] = {
            "LIMIT_BAL": float(limit_bal),
            "SEX": int(sex),
            "EDUCATION": int(education),
            "MARRIAGE": int(marriage),
            "AGE": int(age),
            **pay_values,
            **bill_values,
            **pamt_values,
        }

        try:
            resp = httpx.post(f"{api_url.rstrip('/')}/predict", json=payload, timeout=10.0)
            resp.raise_for_status()
            result = resp.json()
        except Exception as exc:
            st.error(f"Falha ao consultar a API ({api_url}/predict): {exc}")
            return

        prob = float(result["default_probability"])
        st.markdown("---")
        st.markdown("### Resultado da Inferência")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Probabilidade de Inadimplência", f"{prob * 100:.2f}%")
        m2.metric("Classificação", f"{result['default_label']} ({result['default_prediction']})")
        m3.metric("Faixa de Risco", result["risk_band"])
        m4.metric("Threshold Calibrado", f"{result['threshold_used']:.3f}")

        st.progress(min(max(prob, 0.0), 1.0))

        band = result["risk_band"]
        action_msg = f"**Recomendação Operacional:** {result['recommended_action']}"
        if band == "Baixo":
            st.success(action_msg)
        elif band == "Moderado":
            st.warning(action_msg)
        else:
            st.error(action_msg)

        with st.expander("Inspecionar requisição e resposta JSON da API"):
            col_req, col_res = st.columns(2)
            col_req.markdown("**Payload enviado (`POST /predict`)**")
            col_req.json(payload)
            col_res.markdown("**Resposta da API (`200 OK`)**")
            col_res.json(result)


def _render_batch_prediction_tab(api_url: str, api_online: bool) -> None:
    st.subheader("Predição em Lote (POST /predict/batch)")
    st.caption(
        "Avalie múltiplos clientes de uma só vez usando uma amostra real do conjunto hold-out (`test.csv`) ou enviando um CSV."
    )

    mode = st.radio(
        "Fonte dos dados em lote:",
        options=["Amostra do conjunto de teste (hold-out)", "Upload de arquivo CSV"],
        horizontal=True,
    )

    df_batch: pd.DataFrame | None = None
    has_ground_truth = False

    if mode == "Amostra do conjunto de teste (hold-out)":
        if not TEST_DATA_PATH.exists():
            st.warning("Arquivo `pipeline_dados/outputs/test.csv` não encontrado. Execute a Etapa 1 primeiro.")
            return
        df_test = pd.read_csv(TEST_DATA_PATH)
        c1, c2 = st.columns(2)
        n_rows = c1.slider("Quantidade de clientes na amostra", min_value=5, max_value=100, value=15, step=5)
        seed = c2.number_input("Semente aleatória", min_value=0, max_value=9999, value=42, step=1)
        df_batch = df_test.sample(n=n_rows, random_state=int(seed)).reset_index(drop=True)
        has_ground_truth = TARGET_COL in df_batch.columns
    else:
        uploaded = st.file_uploader("Envie um CSV contendo as 23 colunas de entrada", type=["csv"])
        if uploaded is not None:
            df_uploaded = pd.read_csv(uploaded)
            missing_cols = [c for c in RAW_FEATURE_COLS if c not in df_uploaded.columns]
            if missing_cols:
                st.error(f"Colunas obrigatórias ausentes no CSV: {missing_cols}")
                return
            df_batch = df_uploaded.head(500).copy()
            has_ground_truth = TARGET_COL in df_batch.columns

    if df_batch is not None:
        st.dataframe(df_batch.head(10), width="stretch")
        if st.button("Executar Predição em Lote via API", type="primary"):
            if not api_online:
                st.error("A API FastAPI está offline. Suba o servidor Uvicorn antes de executar o lote.")
                return

            clients_payload = df_batch[RAW_FEATURE_COLS].to_dict(orient="records")
            try:
                resp = httpx.post(
                    f"{api_url.rstrip('/')}/predict/batch",
                    json={"clients": clients_payload},
                    timeout=20.0,
                )
                resp.raise_for_status()
                batch_result = resp.json()
            except Exception as exc:
                st.error(f"Erro na requisição em lote: {exc}")
                return

            preds_df = pd.DataFrame(batch_result["predictions"])
            out_df = pd.concat(
                [
                    df_batch[["LIMIT_BAL", "AGE", "PAY_1", "BILL_AMT1", "PAY_AMT1"]].reset_index(drop=True),
                    preds_df[["default_probability", "default_prediction", "default_label", "risk_band"]],
                ],
                axis=1,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Total de Clientes", batch_result["total"])
            m2.metric("Inadimplentes Previstos", batch_result["predicted_defaults"])
            m3.metric("Taxa Prevista no Lote", f"{batch_result['default_rate_batch'] * 100:.1f}%")

            if has_ground_truth:
                out_df["real_default"] = df_batch[TARGET_COL].astype(int).values
                acc = float((out_df["default_prediction"] == out_df["real_default"]).mean())
                st.info(
                    f"Acurácia nesta amostra hold-out: **{acc * 100:.1f}%** "
                    "(comparando `default_prediction` com `real_default`)."
                )

            st.dataframe(out_df, width="stretch")
            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Baixar resultados em CSV",
                data=csv_bytes,
                file_name="predicoes_lote_credito.csv",
                mime="text/csv",
            )


def _render_dashboard_tab(api_url: str) -> None:
    st.subheader("Painel do Modelo Campeão, Experimentos e EDA")

    info = _fetch_model_info(api_url)
    if info:
        hm = info.get("holdout_metrics", {})
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Modelo Campeão", info["model_name"])
        c2.metric("ROC-AUC (Hold-out)", f"{hm.get('roc_auc', 0.0):.4f}")
        c3.metric("PR-AUC (Hold-out)", f"{hm.get('pr_auc', 0.0):.4f}")
        c4.metric("F1-Score (Hold-out)", f"{hm.get('f1_score', 0.0):.4f}")
        c5.metric("Threshold Ótimo", f"{info['optimal_threshold']:.3f}")

        if info.get("_source") == "local_metadata_fallback":
            st.caption("Exibindo metadados locais (`model_metadata.json`), pois a API está offline.")

    st.markdown("#### Comparação dos 6 Modelos Candidatos (CV Estratificada 5-Fold)")
    if EXPERIMENT_CSV_PATH.exists():
        exp_df = pd.read_csv(EXPERIMENT_CSV_PATH)
        st.dataframe(exp_df, width="stretch", hide_index=True)
    else:
        st.info("Execute a Etapa 2 para gerar `experiment_results.csv`.")

    st.markdown("#### Galeria de Gráficos (Avaliação de Modelos & Análise Exploratória)")
    gallery_choice = st.radio(
        "Conjunto de gráficos:",
        options=["Etapa 2 — Avaliação do Modelo Campeão", "Etapa 1 — Análise Exploratória (EDA)"],
        horizontal=True,
    )

    target_dir = MODEL_FIGURES_DIR if "Etapa 2" in gallery_choice else DATA_FIGURES_DIR
    images = sorted(target_dir.glob("*.png")) if target_dir.exists() else []
    if not images:
        st.info(f"Nenhum gráfico encontrado em `{target_dir}`.")
        return

    for idx in range(0, len(images), 2):
        cols = st.columns(2)
        for col, img_path in zip(cols, images[idx : idx + 2]):
            caption = img_path.stem.replace("_", " ").title()
            col.image(str(img_path), caption=caption, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="ESI - Predição de Inadimplência",
        page_icon="💳",
        layout="wide",
    )
    _init_form_state()

    with st.sidebar:
        st.title("Configuração do Serviço")
        api_url = st.text_input("URL da API FastAPI", value=DEFAULT_API_URL)
        api_online, health_payload = _check_api_health(api_url)

        if api_online and isinstance(health_payload, dict):
            st.success(
                f"**API Online**\n\n"
                f"Modelo: `{health_payload.get('model_name')}` v{health_payload.get('model_version')}"
            )
        else:
            st.error("**API Offline**")
            st.code(
                ".\\.venv\\Scripts\\python.exe -m uvicorn servicos.app:app --host 127.0.0.1 --port 8000",
                language="powershell",
            )

        st.markdown("---")
        st.markdown(
            "**Arquitetura do Sistema**\n"
            "1. `pipeline_dados/` → ETL + EDA\n"
            "2. `pipeline_modelos/` → CV + Campeão `.joblib`\n"
            "3. `servicos/` → API REST (FastAPI)\n"
            "4. `interface/` → App Streamlit (cliente HTTP)"
        )
        st.markdown(f"[Abrir Swagger UI (/docs)]({api_url.rstrip('/')}/docs)")

    st.title("Sistema Inteligente de Predição de Inadimplência")
    st.caption("Trabalho Final — Engenharia de Sistemas Inteligentes (CK0444 / UFC)")

    tab1, tab2, tab3 = st.tabs(
        [
            "Simulador Individual (API)",
            "Predição em Lote (API)",
            "Painel do Modelo & EDA",
        ]
    )
    with tab1:
        _render_single_prediction_tab(api_url, api_online)
    with tab2:
        _render_batch_prediction_tab(api_url, api_online)
    with tab3:
        _render_dashboard_tab(api_url)


if __name__ == "__main__":
    main()
