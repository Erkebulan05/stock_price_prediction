import pandas as pd

def preprocessing_data(df):
    """
    Предобработка загруженных данных
    """

    df = df.copy()

    # Проверяем есть ли столбец 'Date'
    if 'Date' not in df.columns:
        df.reset_index(inplace=True)
    
    
    df['Date'] = pd.to_datetime(df['Date'])

    
    # Проверяем есть ли столбец Adj Close (скорректированная цена)
    if 'Adj Close' in df.columns:
        close_col = 'Adj Close'
    else:
        close_col = 'Close'


    # Date остаётся столбцом но дублируется в индексе
    df.index = df['Date']

    df = df.sort_index()

    df = df.drop_duplicates()

    df = df.ffill()


    # Возвращаем очищенный и подготовленный Df
    return df




