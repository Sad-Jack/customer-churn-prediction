# Customer Churn Prediction

Проект для предсказания оттока клиентов на датасете **Telco Customer Churn**.

## Цель проекта

- предсказать, уйдёт клиент или нет;
- подготовить воспроизводимый pipeline для обучения;
- сохранить финальную модель;
- сделать простое Streamlit-приложение для прогноза.

## Что уже есть в проекте

- `explore_dataset.py` - быстрый просмотр датасета через `pandas`;
- `src/` - основной код для загрузки данных, preprocessing, обучения и inference;
- `train_model.py` - точка входа для обучения модели;
- `app/streamlit_app.py` - интерфейс приложения;
- `datasets/Telco-Customer-Churn.csv` - исходный датасет.

## Структура проекта

```text
Customer Churn Prediction/
├── app/
├── datasets/
├── models/
├── notebooks/
├── reports/
├── src/
├── DATASET_OVERVIEW.md
├── PROJECT_PLAN.md
├── PROJECT_STRUCTURE.md
├── explore_dataset.py
├── train_model.py
├── README.md
└── requirements.txt
```

## Как запустить проект

### 1. Установить зависимости

```bash
pip install -r requirements.txt
```

### 2. Посмотреть датасет

```bash
python explore_dataset.py
```

### 3. Обучить модели и сохранить лучшую

```bash
python train_model.py
```

После обучения появятся:

- `models/churn_model.pkl` - сохранённый артефакт модели;
- `reports/model_comparison.csv` - сравнение моделей;
- `reports/best_model_summary.md` - краткое объяснение выбора.

### 4. Запустить Streamlit-приложение

```bash
streamlit run app/streamlit_app.py
```

## Какие модели сравниваются

- `DummyClassifier` как baseline;
- `LogisticRegression`;
- `DecisionTreeClassifier`;
- `RandomForestClassifier`.

## Главная идея реализации

- сначала очищаем данные;
- отдельно собираем preprocessing через `ColumnTransformer`;
- заворачиваем preprocessing и модель в единый `Pipeline`;
- сравниваем модели по одинаковым метрикам;
- сохраняем лучшую модель для дальнейшего использования в приложении.
