import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet


# Заголовок приложения

st.title("Прогнозирование цены акции ")


# Ввод тикера

ticker = st.text_input("Введите тикер акции", "AAPL")


# Загрузка исторических данных

uploaded_file = st.file_uploader("Выберите CSV с историческими данными", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    if 'Close' not in df.columns:
        st.error("CSV должен содержать столбец 'Close'")
    else:
        df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
        df = df.dropna(subset=['Close']).reset_index(drop=True)
        st.session_state.df = df.copy()
        st.success(f"Данные для {ticker} успешно загружены!")


# Отображение исторических данных

if "df" in st.session_state:
    st.subheader("Исторические данные")
    st.line_chart(st.session_state.df["Close"])


# Прогноз на следующий день с ElasticNet

if st.button("Прогноз на следующий день (ElasticNet)"):
    if "df" not in st.session_state:
        st.error("Сначала загрузите данные")
    else:
        df = st.session_state.df.copy()

        # Минимальные признаки для ElasticNet
        df['SMA_7'] = df['Close'].rolling(7).mean()
        df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['Close_lag1'] = df['Close'].shift(1)
        df['Close_lag2'] = df['Close'].shift(2)

        df = df.dropna()
        
        if df.shape[0] == 0:
            st.error("Недостаточно данных для прогноза. Добавьте больше исторических данных.")
        else:
            features = ['Close', 'SMA_7', 'EMA_20', 'Close_lag1', 'Close_lag2']
            X = df[features]
            y = df['Close']

            # Стандартизация
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # ElasticNet
            model = ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=10000)
            model.fit(X_scaled, y)

            # Прогноз на следующий день
            last_row = X.iloc[-1:].copy()
            last_scaled = scaler.transform(last_row)
            next_day_price = model.predict(last_scaled)[0]

            st.subheader("Прогноз на следующий день")
            st.metric("Цена на следующий день", f"${next_day_price:.2f}")

            # График прогноза
            plt.figure(figsize=(6,4))
            plt.plot([next_day_price], marker='o', color='orange')
            plt.title(f'{ticker} — Прогноз на следующий день')
            plt.xticks([0], ['День +1'])
            plt.ylabel("Цена ($)")
            plt.grid(True)
            st.pyplot(plt.gcf())
            plt.close()



# Долгосрочный прогноз на 30 дней и 6 месяцев

if st.button("Показать долгосрочный прогноз"):
    try:
        future_df = pd.read_csv("future_preds.csv")
        future_preds = future_df["Close"].values

        # Проверка длины массива
        if len(future_preds) < 126:
            st.error("В CSV недостаточно прогнозных данных (нужно минимум 126 дней)")
        else:
            price_30 = future_preds[29]    # через 30 дней
            price_6m = future_preds[125]   # через 6 месяцев (≈ 126 торговых дней)

            st.metric("Цена через 30 дней", f"${price_30:.2f}")
            st.metric("Цена через 6 месяцев", f"${price_6m:.2f}")

            # График долгосрочного прогноза
            plt.figure(figsize=(10,4))
            plt.plot(future_preds, marker='o', linestyle='-')
            plt.title(f"{ticker} — Долгосрочный прогноз")
            plt.xlabel("Дни")
            plt.ylabel("Цена ($)")
            st.pyplot(plt.gcf())
            plt.close()
    except Exception as e:
        st.error(f"Ошибка при построении долгосрочного прогноза: {e}")
