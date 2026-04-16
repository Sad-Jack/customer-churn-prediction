"""
Упрощённая точка входа для обучения модели.

Этот файл нужен для удобного запуска из корня проекта:
python train_model.py
"""

try:
    from src.train import main
except ModuleNotFoundError as error:
    missing_module = error.name or "unknown dependency"
    raise SystemExit(
        f"Missing dependency: {missing_module}. "
        "Install packages with `pip install -r requirements.txt`."
    ) from error


if __name__ == "__main__":
    main()
