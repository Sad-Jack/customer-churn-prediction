from __future__ import annotations

import pickle
from typing import Dict, Tuple

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import MODEL_PATH, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from src.data_loader import clean_telco_data, load_raw_data, split_features_and_target
from src.evaluate import build_classification_report, evaluate_model, results_to_dataframe
from src.preprocess import build_preprocessor


def build_model_catalog() -> Dict[str, object]:
    """
    Возвращает набор моделей для сравнения.

    DummyClassifier нужен как baseline:
    он показывает, даёт ли "настоящая" модель реальный прирост.
    """
    return {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def make_pipeline(estimator, X: pd.DataFrame) -> Tuple[Pipeline, int, int]:
    """
    Собирает единый sklearn Pipeline:
    preprocessing -> model.

    Это удобно, потому что при обучении и предсказании
    используется одна и та же логика обработки данных.
    """
    preprocessor, numeric_features, categorical_features = build_preprocessor(X)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )

    return pipeline, len(numeric_features), len(categorical_features)


def choose_best_model_name(results_df: pd.DataFrame) -> str:
    """
    Берём первую строку после сортировки:
    это модель с лучшим test F1, а затем и ROC-AUC.
    """
    return results_df.loc[0, "model_name"]


def save_model_artifact(artifact: dict) -> None:
    """
    Сохраняет финальную модель и служебную информацию в pickle.

    Внутри хранится не только сама pipeline-модель,
    но и метаданные, полезные для приложения и отчётов.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(artifact, file)


def save_reports(results_df: pd.DataFrame, best_model_name: str, classification_report_text: str) -> None:
    """
    Сохраняет отчёты по результатам обучения.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    comparison_path = REPORTS_DIR / "model_comparison.csv"
    summary_path = REPORTS_DIR / "best_model_summary.md"

    results_df.to_csv(comparison_path, index=False)

    best_row = results_df[results_df["model_name"] == best_model_name].iloc[0]

    summary_lines = [
        "# Best Model Summary",
        "",
        f"- Лучшая модель: `{best_model_name}`",
        f"- Выбор сделан по `test_f1 = {best_row['test_f1']:.4f}`",
        f"- Дополнительно учтён `test_roc_auc = {best_row['test_roc_auc']:.4f}`",
        f"- `test_recall = {best_row['test_recall']:.4f}` важен, потому что в churn-задаче нежелательно пропускать клиентов, которые собираются уйти",
        "",
        "## Classification Report",
        "",
        "```text",
        classification_report_text.rstrip(),
        "```",
    ]

    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")


def train_and_compare_models() -> pd.DataFrame:
    """
    Полный цикл обучения:
    1. Загрузка и очистка данных.
    2. Деление на train/test.
    3. Обучение нескольких моделей.
    4. Сравнение метрик.
    5. Сохранение лучшей модели и отчётов.
    """
    raw_df = load_raw_data()
    cleaned_df = clean_telco_data(raw_df)
    X, y = split_features_and_target(cleaned_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model_catalog = build_model_catalog()

    results = []
    fitted_models = {}

    for model_name, estimator in model_catalog.items():
        pipeline, numeric_count, categorical_count = make_pipeline(estimator, X_train)
        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(pipeline, X_train, y_train, X_test, y_test)

        results.append(
            {
                "model_name": model_name,
                "numeric_feature_count": numeric_count,
                "categorical_feature_count": categorical_count,
                **metrics,
            }
        )

        fitted_models[model_name] = pipeline

    results_df = results_to_dataframe(results)
    best_model_name = choose_best_model_name(results_df)

    # Classification report строим на той модели, которая победила на test.
    best_test_model = fitted_models[best_model_name]
    classification_report_text = build_classification_report(best_test_model, X_test, y_test)

    # Для production-артефакта переобучаем выбранную модель на всех доступных данных.
    # Это уже не влияет на честность test-метрик, потому что сами метрики
    # были посчитаны до этого на отдельном hold-out наборе.
    final_estimator = build_model_catalog()[best_model_name]
    final_pipeline, _, _ = make_pipeline(final_estimator, X)
    final_pipeline.fit(X, y)

    artifact = {
        "model_name": best_model_name,
        "model": final_pipeline,
        "feature_columns": X.columns.tolist(),
        "target_column": "Churn",
        "selection_metric": "test_f1",
        "metrics": results_df.to_dict(orient="records"),
    }

    save_model_artifact(artifact)
    save_reports(results_df, best_model_name, classification_report_text)

    return results_df


def main() -> None:
    results_df = train_and_compare_models()

    print("Model comparison:")
    print(results_df.to_string(index=False))
    print(f"\nSaved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
