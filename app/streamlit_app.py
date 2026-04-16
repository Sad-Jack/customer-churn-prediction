from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import MODEL_PATH
from src.predict import load_model_artifact, predict_customer


YES_NO_LABELS = {
    "Yes": "Да",
    "No": "Нет",
}

GENDER_LABELS = {
    "Female": "Женский",
    "Male": "Мужской",
}

CONTRACT_LABELS = {
    "Month-to-month": "Помесячный",
    "One year": "На 1 год",
    "Two year": "На 2 года",
}

PAYMENT_METHOD_LABELS = {
    "Electronic check": "Электронный чек",
    "Mailed check": "Чек по почте",
    "Bank transfer (automatic)": "Банковский перевод (авто)",
    "Credit card (automatic)": "Кредитная карта (авто)",
}

INTERNET_SERVICE_LABELS = {
    "DSL": "DSL",
    "Fiber optic": "Оптоволокно",
    "No": "Нет",
}

SERVICE_STATUS_LABELS = {
    "No": "Нет",
    "Yes": "Да",
    "No internet service": "Нет интернет-услуги",
    "No phone service": "Нет телефонной услуги",
}

PREDICTION_LABELS = {
    "Churn": "Уйдёт",
    "Stay": "Останется",
}

RISK_LEVEL_LABELS = {
    "Low": "Низкий",
    "Medium": "Средний",
    "High": "Высокий",
}


@st.cache_resource
def get_model_artifact():
    """
    Кэшируем модель, чтобы не читать pickle-файл заново при каждом действии в UI.
    """
    return load_model_artifact(MODEL_PATH)


def main() -> None:
    st.set_page_config(page_title="Прогноз оттока клиентов", layout="wide")

    st.title("Прогноз оттока клиентов")
    st.write(
        "Приложение использует обученную модель и оценивает вероятность того, "
        "что клиент уйдёт."
    )

    if not MODEL_PATH.exists():
        st.warning("Сначала обучи модель: `python train_model.py`.")
        st.stop()

    artifact = get_model_artifact()
    st.caption(f"Текущая модель: {artifact['model_name']}")

    with st.form("prediction_form"):
        st.subheader("Профиль клиента")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Пол", ["Female", "Male"], format_func=lambda x: GENDER_LABELS[x])
            senior_citizen = st.selectbox(
                "Пенсионер",
                [0, 1],
                format_func=lambda x: "Да" if x == 1 else "Нет",
            )
            partner = st.selectbox("Есть партнёр", ["Yes", "No"], format_func=lambda x: YES_NO_LABELS[x])
            dependents = st.selectbox("Есть иждивенцы", ["Yes", "No"], format_func=lambda x: YES_NO_LABELS[x])
            tenure = st.slider("Срок обслуживания (месяцы)", min_value=0, max_value=72, value=12)
            contract = st.selectbox(
                "Тип контракта",
                ["Month-to-month", "One year", "Two year"],
                format_func=lambda x: CONTRACT_LABELS[x],
            )
            paperless_billing = st.selectbox(
                "Электронный счёт",
                ["Yes", "No"],
                format_func=lambda x: YES_NO_LABELS[x],
            )
            payment_method = st.selectbox(
                "Способ оплаты",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                format_func=lambda x: PAYMENT_METHOD_LABELS[x],
            )

        with col2:
            phone_service = st.selectbox("Телефонная связь", ["Yes", "No"], format_func=lambda x: YES_NO_LABELS[x])
            multiple_lines = st.selectbox(
                "Несколько линий",
                ["No", "Yes", "No phone service"],
                format_func=lambda x: SERVICE_STATUS_LABELS[x],
            )
            internet_service = st.selectbox(
                "Интернет",
                ["DSL", "Fiber optic", "No"],
                format_func=lambda x: INTERNET_SERVICE_LABELS[x],
            )
            online_security = st.selectbox(
                "Онлайн-защита",
                ["No", "Yes", "No internet service"],
                format_func=lambda x: SERVICE_STATUS_LABELS[x],
            )
            online_backup = st.selectbox(
                "Онлайн-резервное копирование",
                ["No", "Yes", "No internet service"],
                format_func=lambda x: SERVICE_STATUS_LABELS[x],
            )
            device_protection = st.selectbox(
                "Защита устройства",
                ["No", "Yes", "No internet service"],
                format_func=lambda x: SERVICE_STATUS_LABELS[x],
            )
            tech_support = st.selectbox(
                "Техподдержка",
                ["No", "Yes", "No internet service"],
                format_func=lambda x: SERVICE_STATUS_LABELS[x],
            )
            streaming_tv = st.selectbox(
                "Стриминговое ТВ",
                ["No", "Yes", "No internet service"],
                format_func=lambda x: SERVICE_STATUS_LABELS[x],
            )
            streaming_movies = st.selectbox(
                "Стриминговые фильмы",
                ["No", "Yes", "No internet service"],
                format_func=lambda x: SERVICE_STATUS_LABELS[x],
            )

        st.subheader("Платежи")

        charges_col1, charges_col2 = st.columns(2)
        with charges_col1:
            monthly_charges = st.number_input(
                "Ежемесячный платёж",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=0.5,
            )
        with charges_col2:
            suggested_total = round(tenure * monthly_charges, 2)
            # Верхнюю границу делаем с запасом, чтобы Streamlit не падал,
            # если рассчитанная сумма превышает жёстко заданный лимит.
            max_total_charges = max(20000.0, suggested_total)
            total_charges = st.number_input(
                "Суммарные платежи",
                min_value=0.0,
                max_value=max_total_charges,
                value=float(suggested_total),
                step=1.0,
            )

        st.caption(
            "Подсказка: если клиент новый, `Суммарные платежи` часто близки к 0. "
            "Если клиент давно в компании, обычно это накопленная сумма за весь срок."
        )

        submitted = st.form_submit_button("Сделать прогноз")

    if submitted:
        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        result = predict_customer(customer_data)
        prediction_label = PREDICTION_LABELS[result["prediction_label"]]
        risk_level_label = RISK_LEVEL_LABELS[result["risk_level"]]

        st.subheader("Результат прогноза")

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Прогноз", prediction_label)
        metric_col2.metric("Вероятность оттока", f"{result['churn_probability']:.1%}")
        metric_col3.metric("Уровень риска", risk_level_label)

        if result["prediction_label"] == "Churn":
            st.error("Модель считает, что клиент с высокой вероятностью уйдёт.")
        else:
            st.success("Модель считает, что клиент, скорее всего, останется.")


if __name__ == "__main__":
    main()
