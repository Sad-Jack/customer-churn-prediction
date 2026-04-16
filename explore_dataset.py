from pathlib import Path

import pandas as pd


# Путь до исходного датасета внутри проекта.
DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "Telco-Customer-Churn.csv"


def main() -> None:
    # Загружаем CSV в DataFrame для первичного анализа.
    df = pd.read_csv(DATASET_PATH)

    print(f"Dataset path: {DATASET_PATH}")

    # Размер таблицы помогает быстро понять объём данных:
    # сколько у нас объектов (строк) и сколько признаков (колонок).
    print(f"Shape: {df.shape}")

    # Список колонок нужен, чтобы увидеть все признаки
    # и сразу понять, какие поля могут быть target, ID и фичами.
    print("\nColumns:")
    print(df.columns.tolist())

    # Типы данных показывают, какие признаки уже числовые,
    # а какие pandas считает строковыми и потребуют обработки.
    print("\nData types:")
    print(df.dtypes)

    # Проверка на пропуски через isnull() показывает обычные NaN-значения.
    print("\nMissing values:")
    print(df.isnull().sum())

    # Отдельно проверяем пустые строки и строки из пробелов.
    # Для этого датасета это важно, потому что такие значения
    # могут не считаться пропусками, но ломают приведение типов.
    print("\nBlank strings after strip:")
    blank_like = df.apply(lambda col: col.astype(str).str.strip().eq("").sum())
    print(blank_like[blank_like > 0])

    # Распределение target нужно, чтобы увидеть баланс классов
    # и понять, насколько accuracy можно доверять как основной метрике.
    print("\nTarget distribution:")
    print(df["Churn"].value_counts(dropna=False))

    # describe() по числовым колонкам помогает быстро увидеть
    # диапазоны значений, средние и возможные аномалии.
    print("\nDescribe numeric:")
    print(df.describe())

    # describe(include="all") показывает сводку и по категориальным признакам:
    # количество уникальных значений, самые частые категории и их частоту.
    print("\nDescribe all:")
    print(df.describe(include="all").transpose())

    # Первые строки нужны для визуальной проверки:
    # как выглядят реальные записи и нет ли странных значений.
    print("\nHead:")
    print(df.head())


if __name__ == "__main__":
    main()
