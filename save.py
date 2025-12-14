import pandas as pd
import yfinance as yf

ticker = "AAPL"
df = yf.download(ticker, period="5y")

# Проверка столбцов
required_cols = ['Open','High','Low','Close','Adj Close','Volume']

for col in required_cols:
    if col not in df.columns:
        if col == 'Adj Close':
            df['Adj Close'] = df['Close']  # если нет Adjusted Close, используем Close
        else:
            raise ValueError(f"Отсутствует колонка {col}")

# Сохраняем CSV с полными данными
df.to_csv(f"{ticker}_full.csv")


