from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from src.config import DATASET_PATH, ID_COLUMN, TARGET_COLUMN


def load_raw_data(dataset_path=DATASET_PATH) -> pd.DataFrame:
    """
    Загружает исходный CSV как есть.

    Этот шаг полезен отдельно от очистки, потому что на старте проекта
    часто нужно посмотреть "сырые" данные и понять, где есть проблемы.
    """
    return pd.read_csv(dataset_path)


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Выполняет минимальную, но важную очистку датасета.

    Что исправляем:
    1. В TotalCharges есть значения из пробелов, их превращаем в NaN.
    2. После этого приводим TotalCharges к числу.
    3. SeniorCitizen оставляем числовым бинарным признаком 0/1.
    """
    cleaned_df = df.copy()

    cleaned_df["TotalCharges"] = cleaned_df["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True)
    cleaned_df["TotalCharges"] = pd.to_numeric(cleaned_df["TotalCharges"], errors="coerce")
    cleaned_df["SeniorCitizen"] = cleaned_df["SeniorCitizen"].astype("int64")

    return cleaned_df


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Делит датасет на признаки X и target y.

    customerID убираем, потому что это идентификатор клиента, а не полезный признак.
    Target переводим в 0/1, чтобы модели и метрики работали предсказуемо.
    """
    dataset = df.copy()

    X = dataset.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y = dataset[TARGET_COLUMN].map({"No": 0, "Yes": 1})

    return X, y


def get_feature_groups(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Автоматически делит признаки на числовые и категориальные.

    Это важно для ColumnTransformer:
    числовые и категориальные колонки будут обрабатываться по-разному.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    return numeric_features, categorical_features
