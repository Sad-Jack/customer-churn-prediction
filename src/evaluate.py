from __future__ import annotations

from typing import Dict, List

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_metrics(y_true, y_pred, y_proba) -> Dict[str, float]:
    """
    Считает набор метрик, по которым будем сравнивать модели.

    Здесь важны не только accuracy, но и precision/recall/F1/ROC-AUC,
    потому что для churn-задач нас обычно интересует качество
    нахождения уходящих клиентов, а не только общий процент попаданий.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def evaluate_model(model, X_train, y_train, X_test, y_test) -> Dict[str, float]:
    """
    Оценивает модель и на train, и на test.

    Такое сравнение помогает быстро заметить переобучение:
    если на train всё очень хорошо, а на test заметно хуже,
    значит модель, скорее всего, переобучилась.
    """
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_probabilities = model.predict_proba(X_train)[:, 1]
    test_probabilities = model.predict_proba(X_test)[:, 1]

    train_metrics = calculate_metrics(y_train, train_predictions, train_probabilities)
    test_metrics = calculate_metrics(y_test, test_predictions, test_probabilities)

    metrics = {f"train_{name}": value for name, value in train_metrics.items()}
    metrics.update({f"test_{name}": value for name, value in test_metrics.items()})

    return metrics


def build_classification_report(model, X_test, y_test) -> str:
    """
    Готовит текстовый classification report для финальной модели.
    """
    predictions = model.predict(X_test)
    return classification_report(y_test, predictions, digits=4, zero_division=0)


def results_to_dataframe(results: List[Dict[str, float]]) -> pd.DataFrame:
    """
    Превращает список результатов в DataFrame и сортирует по test F1.

    F1 выбран главным критерием, потому что он балансирует precision и recall.
    Если F1 одинаковый, вторая опора - ROC-AUC.
    """
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by=["test_f1", "test_roc_auc"], ascending=False).reset_index(drop=True)
    return results_df
