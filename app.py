import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


@st.cache_resource
def load():
    with Path(__file__).with_name("model.pickle").open("rb") as file:
        return pickle.load(file)


st.set_page_config(page_title="Цена автомобиля", layout="centered")
data = load()
model = data["model"]
prep = model[0]
med = data["med"]
names = {
    "year": "Год выпуска", "km_driven": "Пробег, км",
    "mileage": "Километры на литр или кг топлива", "engine": "Объём двигателя, см³",
    "max_power": "Мощность, bhp", "fuel": "Топливо", "seller_type": "Тип продавца",
    "transmission": "Коробка передач", "owner": "Владелец по счёту", "seats": "Число мест"
}
st.title("Цена подержанного автомобиля")
st.write("Укажите характеристики машины, чтобы получить оценку по объявлениям из выборки.")
row = {}
with st.form("car"):
    for col in prep.transformers_[0][2]:
        if col in ["year", "km_driven", "engine"]:
            row[col] = st.number_input(names[col], min_value=1 if col == "year" else 0,
                                       value=int(med[col]), step=1)
        else:
            row[col] = st.number_input(names[col], min_value=0.0, value=float(med[col]))
    encoder = prep.named_transformers_["cat"]
    defaults = ["Diesel", "Individual", "Manual", "First Owner", 5]
    for col, values, start in zip(prep.transformers_[1][2], encoder.categories_, defaults):
        options = list(values)
        row[col] = st.selectbox(names[col], options, index=options.index(start))
    submit = st.form_submit_button("Рассчитать цену")
if submit:
    car = pd.DataFrame([row], columns=data["cols"])
    price = model.predict(car)[0]
    st.metric("Прогноз в единицах цены исходных данных", f"{price:,.0f}".replace(",", " "))
    if price < 0:
        st.write("Модель дала отрицательную цену. Для этой машины прогноз неприменим.")

st.header("Что видно в обучающей выборке")
st.subheader("Распределение цен")
prices = data["prices"]
edges = np.geomspace(prices.index.min(), prices.index.max() + 1, 16)
counts, _ = np.histogram(prices.index, bins=edges, weights=prices.values)
bins = [f"{left:,.0f}–{right:,.0f}".replace(",", " ") for left, right in zip(edges, edges[1:])]
hist = pd.DataFrame({"Цена": bins, "Объявления": counts})
st.bar_chart(hist, x="Цена", y="Объявления", sort=False)
st.caption("Ширина интервалов растёт вместе с ценой, чтобы были видны дорогие автомобили.")
st.subheader("Медианная цена по типу коробки")
st.bar_chart(data["gear"].rename_axis("Коробка").rename("Медианная цена"))

st.header("Как признаки меняют прогноз")
st.write("Для числового признака вес показывает изменение цены при росте на одно стандартное отклонение. Для категории вес показывает разницу с базовой категорией при остальных равных признаках.")
labels = [names[col] for col in prep.transformers_[0][2]]
base = []
for col, values, index in zip(prep.transformers_[1][2], encoder.categories_, encoder.drop_idx_):
    base.append(f"{names[col]} — {values[index]}")
    labels.extend(f"{names[col]} — {v}" for i, v in enumerate(values) if i != index)
st.caption("Базовые категории. " + ", ".join(base))
weights = pd.DataFrame({"Признак": labels, "Вес": model[-1].coef_}).sort_values("Вес")
st.bar_chart(weights, x="Признак", y="Вес", horizontal=True, sort=False, height=580)
