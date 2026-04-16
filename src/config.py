from pathlib import Path


# Корень проекта нужен, чтобы все остальные пути строились единообразно
# и не зависели от того, из какой директории запускают скрипт.
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "datasets" / "Telco-Customer-Churn.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
MODEL_PATH = MODELS_DIR / "churn_model.pkl"

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

TEST_SIZE = 0.2
RANDOM_STATE = 42
