"""Configurações, caminhos e metadados de domínio do Pipeline de Dados."""

from pathlib import Path

# Diretórios principais do projeto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "UCI_Credit_Card.csv"

DATA_PIPELINE_DIR = Path(__file__).resolve().parent
DATA_OUTPUTS_DIR = DATA_PIPELINE_DIR / "outputs"
DATA_FIGURES_DIR = DATA_OUTPUTS_DIR / "figures"

PROCESSED_DATA_PATH = DATA_OUTPUTS_DIR / "dados_tratados.csv"
TRAIN_DATA_PATH = DATA_OUTPUTS_DIR / "train.csv"
TEST_DATA_PATH = DATA_OUTPUTS_DIR / "test.csv"
QUALITY_REPORT_PATH = DATA_OUTPUTS_DIR / "data_quality_report.json"

# Reprodutibilidade e particionamento
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Mapeamento de renomeação de colunas
COLUMN_RENAME_MAP = {
    "PAY_0": "PAY_1",
    "default.payment.next.month": "default",
}

TARGET_COL = "default"
ID_COL = "ID"

# Esquema das 23 features originais após padronização de nomes
CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]

PAY_STATUS_COLS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMT_COLS = [
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
]
PAY_AMT_COLS = [
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]
NUMERIC_BASE_COLS = ["LIMIT_BAL", "AGE"] + PAY_STATUS_COLS + BILL_AMT_COLS + PAY_AMT_COLS
RAW_FEATURE_COLS = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_STATUS_COLS + BILL_AMT_COLS + PAY_AMT_COLS

# Domínios válidos após consolidação de categorias não documentadas
EDUCATION_VALID_MAP = {
    0: 4,  # Não documentado -> Outros
    1: 1,  # Pós-graduação
    2: 2,  # Universidade
    3: 3,  # Ensino médio
    4: 4,  # Outros
    5: 4,  # Desconhecido -> Outros
    6: 4,  # Desconhecido -> Outros
}

MARRIAGE_VALID_MAP = {
    0: 3,  # Não documentado -> Outros
    1: 1,  # Casado(a)
    2: 2,  # Solteiro(a)
    3: 3,  # Outros
}

# Rótulos legíveis para gráficos e documentação
SEX_LABELS = {1: "Masculino", 2: "Feminino"}
EDUCATION_LABELS = {
    1: "Pós-graduação",
    2: "Universidade",
    3: "Ensino Médio",
    4: "Outros",
}
MARRIAGE_LABELS = {
    1: "Casado(a)",
    2: "Solteiro(a)",
    3: "Outros",
}
TARGET_LABELS = {0: "Adimplente (0)", 1: "Inadimplente (1)"}
