from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import pandas as pd

from src.config import MODEL_PATH


NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def load_model_artifact(model_path: Path = MODEL_PATH) -> dict:
    """
    Загружает сохранённый артефакт модели.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file was not found: {model_path}. "
            "Train the model first by running `python train_model.py`."
        )

    with open(model_path, "rb") as file:
        return pickle.load(file)


def build_input_dataframe(customer_data: Dict[str, object], feature_columns) -> pd.DataFrame:
    """
    Собирает DataFrame из словаря с данными клиента.

    Это важно, потому что sklearn Pipeline ожидает те же колонки,
    на которых модель обучалась.
    """
    row = {column: customer_data.get(column) for column in feature_columns}
    input_df = pd.DataFrame([row])

    for column in NUMERIC_COLUMNS:
        if column in input_df.columns:
            input_df[column] = pd.to_numeric(input_df[column], errors="coerce")

    return input_df


def get_risk_level(probability: float) -> str:
    """
    Превращает вероятность churn в более человекочитаемый уровень риска.
    """
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Medium"
    return "High"


def predict_customer(customer_data: Dict[str, object], model_path: Path = MODEL_PATH) -> Dict[str, object]:
    """
    Делает прогноз для одного клиента.

    На выходе возвращаем и бинарный класс, и вероятность,
    потому что для бизнес-решений вероятность часто полезнее,
    чем просто ответ Yes/No.
    """
    artifact = load_model_artifact(model_path)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]

    input_df = build_input_dataframe(customer_data, feature_columns)

    churn_probability = float(model.predict_proba(input_df)[0, 1])
    predicted_class = int(model.predict(input_df)[0])

    return {
        "model_name": artifact["model_name"],
        "prediction": predicted_class,
        "prediction_label": "Churn" if predicted_class == 1 else "Stay",
        "churn_probability": churn_probability,
        "risk_level": get_risk_level(churn_probability),
    }
