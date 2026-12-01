import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")
st.title("Прогноз стоимости автомобиля")
st.caption("Учебный проект ML · Ridge-регрессия · цены в индийских рупиях")

@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as f:
        return pickle.load(f)

@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / "eda.csv")

def prepare(raw, bundle):
    cat = bundle["categorical_columns"]
    num = bundle["numeric_columns"]
    missing = [c for c in num + cat if c not in raw.columns]
    if missing:
        raise ValueError("Не хватает столбцов: " + ", ".join(missing))
    data = raw[num + cat].copy()
    for c in num:
        values = data[c].astype("string").str.split().str[0]
        data[c] = pd.to_numeric(values, errors="coerce")
        data[c] = data[c].replace([np.inf, -np.inf], np.nan).fillna(bundle["medians"][c])
    data["engine"] = data["engine"].astype(int)
    for c in cat:
        data[c] = data[c].fillna(bundle["defaults"][c])
        if c == "seats":
            data[c] = pd.to_numeric(data[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(bundle["defaults"][c]).astype(int)
        else:
            data[c] = data[c].astype(str)
    encoded = pd.DataFrame(
        bundle["encoder"].transform(data[cat]),
        columns=bundle["encoder"].get_feature_names_out(cat),
        index=data.index
    )
    return pd.concat([data[num], encoded], axis=1)[bundle["feature_columns"]]

try:
    bundle = load_model()
except Exception as exc:
    st.error(f"Не удалось загрузить модель: {exc}")
    st.stop()

a, b, c = st.columns(3)
a.metric("R² на test", "0.603")
b.metric("Прогнозы с ошибкой ≤ 10%", "26.9%")
c.metric("Ridge alpha", "1000")

pred_tab, eda_tab, coef_tab = st.tabs(["Прогноз цены", "Анализ данных", "Коэффициенты модели"])

labels = {
    "year": "Год выпуска", "km_driven": "Пробег, км",
    "mileage": "Топливная экономичность (км/л или км/кг)",
    "engine": "Объём двигателя, см³", "max_power": "Мощность, bhp",
    "fuel": "Тип топлива", "seller_type": "Тип продавца",
    "transmission": "Коробка передач", "owner": "Владелец",
    "seats": "Количество мест"
}
with pred_tab:
    st.subheader("Введите характеристики или загрузите CSV")
    mode = st.radio("Способ ввода", ["Один автомобиль", "CSV-файл"], horizontal=True)
    raw = None
    if mode == "Один автомобиль":
        with st.form("car"):
            cols = st.columns(2)
            row = {}
            for i, c in enumerate(bundle["numeric_columns"]):
                with cols[i % 2]:
                    if c == "year":
                        row[c] = st.number_input(labels[c], min_value=1900, max_value=2030, value=int(bundle["medians"][c]))
                    else:
                        row[c] = st.number_input(labels[c], min_value=0.0, value=float(bundle["medians"][c]))
            for i, (c, categories) in enumerate(zip(bundle["categorical_columns"], bundle["encoder"].categories_)):
                with cols[i % 2]:
                    opts = list(categories)
                    default = bundle["defaults"][c]
                    row[c] = st.selectbox(labels[c], opts, index=opts.index(default) if default in opts else 0)
            if st.form_submit_button("Предсказать цену", type="primary"):
                raw = pd.DataFrame([row])
    else:
        st.caption("Обязательные столбцы: " + ", ".join(bundle["numeric_columns"] + bundle["categorical_columns"]))
        example = {**bundle["medians"], **bundle["defaults"]}
        st.download_button("Скачать пример CSV", pd.DataFrame([example]).to_csv(index=False), "example.csv", "text/csv")
        upload = st.file_uploader("CSV с характеристиками", type="csv")
        if upload is not None:
            try:
                raw = pd.read_csv(upload)
            except Exception as exc:
                st.error(f"Ошибка чтения CSV: {exc}")
    if raw is not None:
        try:
            if raw.empty:
                raise ValueError("Нет строк для прогноза")
            features = prepare(raw, bundle)
            predicted = bundle["model"].predict(features)
            if len(predicted) == 1:
                st.metric("Прогноз цены", f"₹ {predicted[0]:,.0f}")
            result = raw.copy()
            result["predicted_price"] = predicted
            if (predicted < 0).any():
                st.warning("Получена отрицательная цена: это ограничение линейной модели.")
            st.dataframe(result)
            st.download_button("Скачать прогнозы", result.to_csv(index=False), "predictions.csv", "text/csv")
        except Exception as exc:
            st.error(f"Ошибка прогноза: {exc}")
    st.info("Это ориентировочная оценка, а не рыночная котировка. Модель обучена на исторических данных (до 2020 года). Незнакомые категории кодируются как базовые; пропущенные числа заменяются медианами train.")

with eda_tab:
    st.subheader("Обзор тренировочной выборки")
    data = load_eda()
    st.metric("Автомобилей", len(data))
    field = st.selectbox("Распределение признака", ["selling_price", "max_power", "km_driven", "year", "engine", "mileage"])
    counts, edges = np.histogram(data[field].dropna(), bins=25)
    hist = pd.DataFrame({"Количество": counts}, index=[f"{x:,.1f}–{y:,.1f}" for x, y in zip(edges[:-1], edges[1:])])
    st.bar_chart(hist)
    st.write("Мощность двигателя и цена")
    st.scatter_chart(data, x="max_power", y="selling_price")
    st.write("Медианная цена по типу коробки передач")
    st.bar_chart(data.groupby("transmission")["selling_price"].median())
    st.write("Описательные статистики")
    st.dataframe(data.describe())

with coef_tab:
    st.subheader("Коэффициенты Ridge")
    weights = pd.Series(bundle["model"].named_steps["model"].coef_, index=bundle["feature_columns"], name="Коэффициент")
    weights = weights.loc[weights.abs().sort_values(ascending=False).index]
    st.bar_chart(weights, horizontal=True)
    st.dataframe(weights.to_frame())
    st.caption("Коэффициенты относятся к стандартизированным признакам. Знак показывает направление связи внутри модели, но не причинность.")
