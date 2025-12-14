import pandas as pd 
import yfinance as yf
import os 


def load_data(ticker, start='2015-01-01', end='2025-12-01'):
    """
    Загружает данные с Yahoo Finance и сохраняет в data/raw
    """
    try: 
        # Загрузка данных из yfinance
        df = yf.download(ticker , start = start , end = end , auto_adjust=False)
        
        # Создание папки
        os.makedirs('data/raw' , exist_ok=True)

        # Сохранение в CSV
        df.to_csv(f"data/raw/{ticker}_{start}_{end}.csv")

        if df.empty:
            raise ValueError("Данные не загрузились")
        
        # Возвращает сырой df 
        return df
    except Exception as e:
        print(e)
    