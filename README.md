# Trabalho Final — Engenharia de Sistemas Inteligentes (CK0444 / UFC)

**Tarefa de Aprendizado de Máquina:** Predição de Inadimplência de Cartão de Crédito (*Credit Card Default Prediction*)
**Dataset:** `UCI_Credit_Card.csv` (*Default of Credit Card Clients Dataset* — 30.000 clientes, 25 colunas)

O projeto está organizado nos **três módulos exigidos na especificação (`TrabalhoFinal.pdf`)**, cada um em sua respectiva pasta:

```text
trabalho_final_esi/
├── UCI_Credit_Card.csv                  # Base de dados bruta
├── TrabalhoFinal.pdf                    # Especificação do trabalho
├── requirements.txt                     # Dependências Python fixadas
├── .gitignore                           # Exclusões Git (.venv, caches, etc.)
│
├── pipeline_dados/                      # ETAPA 1 — Módulo de Pipeline de Dados
│   ├── config.py                        # Caminhos, constantes e dicionário de domínio
│   ├── etl.py                           # Extração, limpeza, tratamento, validação e split estratificado
│   ├── eda.py                           # Análise Exploratória de Dados (estatísticas + 6 gráficos)
│   ├── run_pipeline.py                  # Orquestrador executável da Etapa 1
│   ├── test_etl.py                      # Testes automatizados de invariantes do ETL
│   ├── RACIONAL_DADOS.md                # Documentação completa do racional de seleção/tratamento (arguição)
│   └── outputs/                         # Bases tratadas (dados_tratados.csv, train.csv, test.csv), JSONs e gráficos
│
├── pipeline_modelos/                    # ETAPA 2 — Módulo de Pipeline de Modelos
│   ├── features.py                      # Transformador sklearn (18 features financeiras) + ColumnTransformer
│   ├── experiments.py                   # Comparação de 6 algoritmos candidatos em CV Estratificada 5-fold
│   ├── train_champion.py                # Tuning de hiperparâmetros, calibração de threshold e exportação .joblib
│   ├── run_pipeline.py                  # Orquestrador executável da Etapa 2
│   └── artifacts/                       # Binário modelo_campeao.joblib, metadados, tabelas CV e gráficos
│
└── servicos/                            # ETAPA 3 — Módulo de Serviço (API + Demonstração)
    ├── schemas.py                       # Contratos Pydantic de entrada e saída
    ├── predictor.py                     # Encapsulamento do binário .joblib e faixas de risco
    ├── app.py                           # API REST em FastAPI (/health, /model/info, /predict, /predict/batch, /docs, /)
    ├── loop_factory.py                  # Event loop do Windows que filtra o ruído de ConnectionResetError no F5
    ├── static/index.html                # Interface web interativa de demonstração (acessível em /)
    ├── demo_client.py                    # Cliente CLI para demonstração (--local ou --url)
    ├── test_api.py                       # Testes automatizados da API (pytest)
    └── test_loop_factory.py              # Testes do filtro de ConnectionResetError no Windows

└── interface/                           # INTERFACE — Aplicação Streamlit (consome a API REST)
    ├── app.py                           # Simulador individual, predição em lote e painel de modelo/EDA
    └── test_interface.py                # Teste automatizado da interface Streamlit (AppTest)
```

---

## 1. Configuração do Ambiente (`.venv`)

No PowerShell (Windows), a partir da raiz do projeto:

```powershell
# Crie o ambiente virutal 
python -m venv .venv

# Libere a venv para seu usuário
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Ativar o ambiente virtual existente
.\.venv\Scripts\Activate.ps1

# (Opcional, caso precise reinstalar em outra máquina)
pip install -r requirements.txt
```

---

## 2. Execução Passo a Passo

### Etapa 1 — Módulo de Pipeline de Dados (`pipeline_dados/`)

Executa extração, auditoria, limpeza, padronização, divisão estratificada (80% treino / 20% teste hold-out) e Análise Exploratória de Dados:

```powershell
.\.venv\Scripts\python.exe pipeline_dados/run_pipeline.py
```

**Principais decisões documentadas em [`pipeline_dados/RACIONAL_DADOS.md`](pipeline_dados/RACIONAL_DADOS.md):**

- **Remoção de `ID`:** chave artificial sequencial sem valor preditivo.
- **Padronização de nomes:** `PAY_0` → `PAY_1` e `default.payment.next.month` → `default`.
- **Consolidação de códigos não documentados:** `EDUCATION` (`0, 5, 6` → `4 - Outros`, 345 linhas) e `MARRIAGE` (`0` → `3 - Outros`, 54 linhas).
- **Deduplicação sem vazamento:** remoção de **35 registros exatamente duplicados** (restando **29.965 registros**), mantendo 21 perfis idênticos com alvos opostos por representarem incerteza aleatória real.
- **Preservação de faturas negativas:** 1.930 clientes possuem `BILL_AMT < 0` (saldo credor legítimo no domínio bancário).
- **Split estratificado 80/20:** `23.972` treino e `5.993` teste hold-out, ambos com exatos **22,13%** de inadimplência.

---

### Etapa 2 — Módulo de Pipeline de Modelos (`pipeline_modelos/`)

Executa comparação de **6 métodos candidatos** via Validação Cruzada Estratificada (5-fold), tuning de hiperparâmetros do líder, calibração de limiar via probabilidades *out-of-fold* no treino (sem vazamento do teste), avaliação final no hold-out e exportação do binário `modelo_campeao.joblib`:

```powershell
.\.venv\Scripts\python.exe pipeline_modelos/run_pipeline.py
```

> **Dica:** Para retreinar apenas o modelo campeão reaproveitando `experiment_results.csv`, use `--skip-experiments`.

#### Comparação dos 6 Modelos Candidatos (CV Estratificada 5-Fold na Base de Treino)

| Modelo Candidato                            |     ROC-AUC (média ± dp) |           PR-AUC |         F1-Score |           Recall |        Precision |
| ------------------------------------------- | -------------------------: | ---------------: | ---------------: | ---------------: | ---------------: |
| **HistGradientBoosting** *(Líder)* | **0.7881 ± 0.0077** | **0.5641** |           0.5435 |           0.6359 |           0.4745 |
| RandomForest                                |           0.7876 ± 0.0085 |           0.5600 | **0.5493** |           0.5786 | **0.5228** |
| XGBoost                                     |           0.7859 ± 0.0091 |           0.5630 |           0.5423 |           0.6301 |           0.4760 |
| LightGBM                                    |           0.7846 ± 0.0087 |           0.5626 |           0.5388 |           0.6177 |           0.4779 |
| LogisticRegression *(Baseline)*           |           0.7685 ± 0.0087 |           0.5266 |           0.5265 |           0.6316 |           0.4514 |
| DecisionTree                                |           0.7537 ± 0.0065 |           0.5151 |           0.5116 | **0.6374** |           0.4293 |

#### Desempenho do Modelo Campeão (`HistGradientBoosting` tunado) no Hold-out (`test.csv`)

- **Hiperparâmetros ótimos:** `learning_rate=0.04`, `max_iter=150`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=5.0` (`ROC-AUC CV = 0.7891`).
- **ROC-AUC (Hold-out):** `0.7798`
- **PR-AUC (Hold-out):** `0.5619` *(2,54× acima da taxa base de 0,2213)*
- **Threshold Calibrado (OOF no Treino):** `0.5850`
  - Com threshold calibrado (`0.585`): **F1 = 0.5369**, **Precision = 0.5186**, **Recall = 0.5566**, **Accuracy = 78,76%**
  - Com threshold padrão (`0.500`): F1 = 0.5294, Precision = 0.4559, Recall = 0.6312, Accuracy = 75,17%
- **Binário serializado:** `pipeline_modelos/artifacts/modelo_campeao.joblib` (`123,4 KB`), encapsulando `CreditFeatureEngineer` (18 features financeiras derivadas) + `ColumnTransformer` + `HistGradientBoostingClassifier` para eliminar *training-serving skew*.

---

### Etapa 3 — Módulo de Serviço e Demonstração (`servicos/`)

#### 1. Subir a API REST com Uvicorn

```powershell
.\.venv\Scripts\python.exe -m uvicorn servicos.app:app --loop servicos.loop_factory:quiet_loop_factory --host 127.0.0.1 --port 8000
```

> **Nota:** o `--loop servicos.loop_factory:quiet_loop_factory` evita que o terminal seja poluído com `ConnectionResetError [WinError 10054]` a cada atualização da página (F5). Ao recarregar, o navegador cancela a conexão em andamento e o `ProactorEventLoop` do Windows, ao tentar fechar o socket, dispara esse traceback inofensivo. O filtro ignora **somente** esse caso e mantém qualquer outro erro do asyncio visível.

Após subir o servidor, acesse no navegador:

- **Interface Web Interativa de Demonstração:** `http://127.0.0.1:8000/` *(possui botões de perfis pré-preenchidos de Baixo, Moderado e Alto Risco)*
- **Documentação Interativa Swagger (OpenAPI):** `http://127.0.0.1:8000/docs`
- **Status do Serviço:** `http://127.0.0.1:8000/health`
- **Metadados do Modelo:** `http://127.0.0.1:8000/model/info`

#### 2. Subir a Interface Web em Streamlit (`interface/`)

Com a API FastAPI rodando no terminal acima, abra um segundo terminal na raiz do projeto e execute:

```powershell
.\.venv\Scripts\streamlit.exe run interface/app.py
```

A interface abrirá em `http://localhost:8501` com três abas:

- **Simulador Individual (API):** perfis prontos (baixo, moderado e alto risco), formulário completo e inspeção do JSON enviado/recebido de `POST /predict`.
- **Predição em Lote (API):** avaliação em lote sobre amostra do `test.csv` ou upload de CSV via `POST /predict/batch` com exportação dos resultados.
- **Painel do Modelo & EDA:** métricas do modelo campeão (`GET /model/info`), ranking dos 6 candidatos e galeria de gráficos das Etapas 1 e 2.

#### 3. Executar o Cliente de Demonstração via Terminal

```powershell
# Contra o servidor Uvicorn em execução:
.\.venv\Scripts\python.exe servicos/demo_client.py --url http://127.0.0.1:8000

# Ou em modo autônomo (em memória, sem precisar abrir outro terminal):
.\.venv\Scripts\python.exe servicos/demo_client.py --local
```

#### 4. Executar a Suíte de Testes Automatizados

```powershell
.\.venv\Scripts\pytest.exe -v pipeline_dados/test_etl.py pipeline_modelos/test_modelos.py servicos/test_api.py servicos/test_loop_factory.py interface/test_interface.py
```

#### Endpoints Disponíveis

| Método  | Rota               | Descrição                                                                      |
| -------- | ------------------ | -------------------------------------------------------------------------------- |
| `GET`  | `/`              | Interface web de demonstração do serviço                                      |
| `GET`  | `/health`        | Verifica saúde da API e carregamento do binário                                |
| `GET`  | `/model/info`    | Retorna algoritmo campeão, versão, métricas de hold-out e top features        |
| `POST` | `/predict`       | Predição unitária com probabilidade, classe, faixa de risco e ação sugerida |
| `POST` | `/predict/batch` | Predição em lote (até 500 clientes por requisição)                          |
