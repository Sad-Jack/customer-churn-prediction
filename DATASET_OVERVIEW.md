# Dataset Overview

## Source File

- `datasets/Telco-Customer-Churn.csv`

## What Is In The Dataset

Это табличный датасет для задачи бинарной классификации: нужно предсказать, уйдёт клиент (`Churn = Yes`) или останется (`Churn = No`).

## Basic Structure

- Строк: `7043`
- Колонок: `21`
- Target: `Churn`

## Main Columns

### Identifier

- `customerID`

### Demographic Features

- `gender`
- `SeniorCitizen`
- `Partner`
- `Dependents`

### Service And Contract Features

- `tenure`
- `PhoneService`
- `MultipleLines`
- `InternetService`
- `OnlineSecurity`
- `OnlineBackup`
- `DeviceProtection`
- `TechSupport`
- `StreamingTV`
- `StreamingMovies`
- `Contract`
- `PaperlessBilling`
- `PaymentMethod`

### Charges

- `MonthlyCharges`
- `TotalCharges`

## Initial Findings

- В `Churn` два класса: `No = 5174`, `Yes = 1869`.
- Есть дисбаланс классов, но не критичный.
- В датасете нет полностью пустых ячеек на уровне CSV, но в колонке `TotalCharges` есть `11` значений, состоящих из пробела.
- `TotalCharges` нужно будет привести к числовому типу после очистки.
- `customerID` почти наверняка не должен использоваться как признак для модели.
- `SeniorCitizen` технически выглядит как числовой флаг `0/1`, но по смыслу это бинарный признак.
- Значения вроде `No internet service` и `No phone service` нужно осмысленно обработать на этапе preprocessing, а не терять.

## Practical Conclusion

На старте проект выглядит стандартно для churn-задачи: смешанные числовые и категориальные признаки, умеренный дисбаланс классов и небольшой объём очистки перед обучением.
