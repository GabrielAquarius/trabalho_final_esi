# Racional de Seleção, Limpeza e Tratamento de Dados

> **Disciplina:** Engenharia de Sistemas Inteligentes (CK0444) – UFC  
> **Tarefa de Aprendizado de Máquina:** Classificação Binária – Predição de Inadimplência de Cartão de Crédito (*Credit Card Default Prediction*)  
> **Base Original:** `UCI_Credit_Card.csv` (*Default of Credit Card Clients Dataset*, Yeh & Lien, 2009 – Taiwan, abril a setembro de 2005)

---

## 1. Definição do Problema e Recorte de Negócio

O objetivo do sistema inteligente é prever se um cliente de cartão de crédito entrará em **inadimplência no mês seguinte** (`default = 1`) ou permanecerá **adimplente** (`default = 0`), a partir de seu perfil demográfico, limite de crédito e histórico dos últimos **6 meses** de faturas, pagamentos e status de atraso.

- **Unidade de análise:** 1 linha = 1 cliente de cartão de crédito.
- **Horizonte temporal:** Features extraídas dos 6 meses anteriores (abril a setembro de 2005) para prever o evento no mês subsequente (outubro de 2005). Não há vazamento temporal (*data leakage*), pois todos os atributos de entrada são estritamente anteriores ao evento-alvo.

---

## 2. Auditoria da Base Bruta (`UCI_Credit_Card.csv`)

| Aspecto | Achado na Base Bruta |
|---|---|
| Dimensões iniciais | 30.000 registros × 25 colunas |
| Valores nulos (`NaN` / vazios) | 0 valores ausentes em todas as colunas |
| Identificador (`ID`) | 30.000 valores únicos sequenciais (`1` a `30000`) |
| Distribuição do alvo | 23.364 adimplentes (`77,88%`) e 6.636 inadimplentes (`22,12%`) |
| Duplicatas exatas (ignorando `ID`) | 35 registros com todas as 23 features e o mesmo alvo idênticos |
| Perfis idênticos com alvos opostos | 21 combinações de features (ex.: cartões inativos com faturas zeradas) com rótulos `0` e `1` |
| Códigos fora do dicionário | `EDUCATION` contém `0` (14), `5` (280) e `6` (51); `MARRIAGE` contém `0` (54) |
| Valores negativos em `BILL_AMT` | Presentes em clientes com saldo credor/pagamento acima da fatura |

---

## 3. Decisões de Recorte, Limpeza e Tratamento (Justificativa para Arguição)

### 3.1. Remoção da coluna `ID`
- **Ação:** Descarte completo da coluna `ID`.
- **Justificativa:** Trata-se apenas de uma chave artificial sequencial sem significado de domínio. Mantê-la introduziria ruído e risco de memorização (*overfitting*) por modelos baseados em árvores.

### 3.2. Padronização de Nomes de Colunas
- **Ação:** Renomeação de `PAY_0` → `PAY_1` e `default.payment.next.month` → `default`.
- **Justificativa:** No arquivo original, a série temporal de faturas (`BILL_AMT1..6`) e pagamentos (`PAY_AMT1..6`) é indexada de `1` (setembro) a `6` (abril), enquanto o status de pagamento pula do índice `0` direto para o `2` (`PAY_0, PAY_2..6`). Renomear `PAY_0` para `PAY_1` alinha semanticamente os três grupos temporais e simplifica o contrato da API.

### 3.3. Consolidação de Categorias Não Documentadas (`EDUCATION` e `MARRIAGE`)
- **Ação:**
  - `EDUCATION`: códigos `{0, 5, 6}` (345 registros, ~1,15% da base) foram consolidados em `4` (*Outros*).
  - `MARRIAGE`: código `{0}` (54 registros, ~0,18% da base) foi consolidado em `3` (*Outros*).
- **Justificativa:** Segundo o dicionário oficial da UCI, apenas `1..4` são definidos para `EDUCATION` e `1..3` para `MARRIAGE`. Excluir essas 399 linhas desperdiçaria dados válidos de histórico financeiro; mantê-las como categorias raras aumentaria a esparsidade do *One-Hot Encoding* e quebraria a validação de domínio na API. A consolidação em *Outros* preserva 100% da informação financeira com semântica consistente.

### 3.4. Remoção de Duplicatas Exatas e Preservação de Incerteza Real
- **Ação:** Remoção de **35 registros exatamente duplicados** (mesmas 23 features e mesmo alvo, após remoção do `ID`), resultando em **29.965 registros tratados**. Os **21 perfis com mesmas features e alvos divergentes** foram **mantidos**.
- **Justificativa:**
  - Duplicatas exatas podem cair simultaneamente no conjunto de treino e no de teste, gerando **vazamento de dados** e inflando artificialmente as métricas de generalização.
  - Perfis idênticos com alvos opostos representam clientes distintos (principalmente cartões sem movimentação) sujeitos a fatores externos não observados na base (*erro de Bayes* / incerteza aleatória real). Removê-los distorceria artificialmente a distribuição real de produção.

### 3.5. Manutenção de Valores Negativos em `BILL_AMT1..6` e Outliers Financeiros
- **Ação:** Nenhum registro foi excluído por `BILL_AMT < 0` ou por altos valores de `LIMIT_BAL`/`PAY_AMT`.
- **Justificativa:** No domínio bancário, fatura negativa significa **saldo credor** (estorno ou pagamento maior que a fatura anterior), sendo um comportamento legítimo e informativo. Já altos limites de crédito representam clientes de alta renda reais. Em vez de descartar outliers válidos, adotamos transformadores robustos/escalonamento adequado e modelos baseados em árvores no módulo de modelagem.

### 3.6. Semântica Preservada de `PAY_1..PAY_6`
- **Ação:** Mantida a codificação ordinal original (`-2`: sem consumo, `-1`: pago integralmente em dia, `0`: pagamento mínimo/rotativo em dia, `1..8`: meses de atraso).
- **Justificativa:** Embora `-2`, `-1` e `0` representem adimplência, eles capturam perfis distintos de uso do crédito (inativo vs. pagador integral vs. rotativo). Além disso, na etapa de modelagem, essas colunas alimentam features derivadas de risco (máximo atraso, quantidade de meses em atraso e tendência de deterioração).

### 3.7. Divisão Estratificada Treino/Teste (Hold-out 80% / 20%)
- **Ação:** Particionamento estratificado (`stratify=default`, `random_state=42`) em **80% treino** (23.972 registros) e **20% teste hold-out** (5.993 registros).
- **Justificativa:** Como há desbalanceamento moderado (~22,1% de inadimplentes), a estratificação garante proporções idênticas entre treino e teste. O conjunto de teste permanece estritamente intocado durante a seleção de modelos e ajuste de hiperparâmetros (realizados via Validação Cruzada Estratificada de 5 *folds* exclusivamente no treino).

### 3.8. Prevenção de *Training-Serving Skew* (Engenharia de Atributos dentro do Pipeline de Modelo)
- **Ação:** O pipeline de dados entrega as **23 features limpas e padronizadas**; a engenharia de atributos derivados (taxa de utilização do limite, razão pagamento/fatura, contagem/tendência de atrasos, volatilidade de fatura) e o pré-processamento estatístico (*StandardScaler* e *OneHotEncoder*) são encapsulados dentro do `sklearn.pipeline.Pipeline` serializado no Módulo de Modelos.
- **Justificativa:** Evita vazamento de estatísticas do conjunto de teste (*data leakage* de média/desvio-padrão) e garante que o serviço de API receba apenas os 23 campos brutos do cliente, aplicando exatamente as mesmas transformações usadas no treinamento.
