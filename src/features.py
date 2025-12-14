import pandas as pd

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создаём признаки для прогнозирования цены:
    - скользящие средние
    - лаги и доходности
    - волатильность, диапазон
    - RSI, MACD, Bollinger Bands
    - признаки даты
    """
    
    # Скользящие средние
    df['SMA_7'] = df['Close'].rolling(7).mean()
    df['SMA_21'] = df['Close'].rolling(21).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()

    
    # Волатильность и диапазон
    
    df['volatility_21'] = df['Close'].rolling(21).std()
    df['range'] = df['High'] - df['Low']

    
    # Доходности и лаги
    
    df['daily_return'] = df['Close'].pct_change().fillna(0)
    df['return_3d'] = df['Close'].pct_change(periods=3).fillna(0)
    df['Close_lag1'] = df['Close'].shift(1)
    df['Close_lag2'] = df['Close'].shift(2)

    
    # RSI
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    RS = roll_up / roll_down
    df['RSI_14'] = 100 - (100 / (1 + RS))

    
    # MACD
    
    EMA_12 = df['Close'].ewm(span=12, adjust=False).mean()
    EMA_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = EMA_12 - EMA_26
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    
    # Bollinger Bands
    
    sma_20 = df['Close'].rolling(20).mean()
    std_20 = df['Close'].rolling(20).std()
    df['BB_upper'] = sma_20 + 2 * std_20
    df['BB_lower'] = sma_20 - 2 * std_20

    
    # Признаки даты
    
    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter

    
    # Удаляем строки только для больших окон
    
    df = df.iloc[50:]  # удаляем строки, где rolling окна = NaN
    df = df.dropna()   # на всякий случай оставшиеся NaN

    return df

