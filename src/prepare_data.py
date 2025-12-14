import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data
from src.preprocessing import preprocessing_data
from src.features import feature_engineering
from src.model import StockPriceModel



# Функция подготовки данных

def prepare_data(ticker: str, test_size: float = 0.2):
    """
    Загружает данные, делает preprocessing, создаёт признаки,
    добавляет target и разделяет на train/test.
    """
    # 1️⃣ Загрузка и очистка
    df = load_data(ticker)
    
    # Preprocessing data 
    df = preprocessing_data(df)

    # 2️⃣ Feature Engineering
    df = feature_engineering(df)

    # 3️⃣ Создаём target (закрытие на следующий день)
    df['target'] = df['Close'].shift(-1)
    df = df.dropna()

    # 4️⃣ Выбираем признаки
    features = [
        'Open', 'High', 'Low', 'Adj Close', 'Volume',
        'SMA_7', 'SMA_21', 'SMA_50',
        'EMA_20', 'EMA_50',
        'volatility_21', 'range',
        'Close_lag1', 'Close_lag2',
        'RSI_14', 'MACD', 'MACD_signal',
        'BB_upper', 'BB_lower',
        'day_of_week', 'month', 'quarter'
    ]

    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Отсутствуют колонки: {missing}")

    X = df[features]
    y = df['target']
    numeric_cols = X.select_dtypes(include=['float64','int64']).columns
    scaler = StandardScaler()

    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])


    # 5️⃣ Разделение на train/test (shuffle=False для временных рядов)
    split_index = int(len(df) * (1 - test_size))
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    return X_train, X_test, y_train, y_test, df