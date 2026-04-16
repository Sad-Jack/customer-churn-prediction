from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import get_feature_groups


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Собирает preprocessing для проекта.

    Логика такая:
    - числовые признаки заполняем медианой и масштабируем;
    - категориальные признаки заполняем самой частой категорией
      и кодируем через OneHotEncoder.

    Возвращаем не только сам preprocessor, но и списки признаков,
    чтобы потом их можно было показать в отчёте.
    """
    numeric_features, categorical_features = get_feature_groups(X)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # handle_unknown='ignore' нужен, чтобы приложение не падало,
            # если во входе встретится новая категория.
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features
