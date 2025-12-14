import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_data
from src.preprocessing import preprocessing_data
from src.features import feature_engineering
from src.model import StockPriceModel
from src.prepare_data import prepare_data
from sklearn.metrics import mean_squared_error, r2_score

def main():
    ticker = "AAPL"

    
    # Подготовка данных
    X_train, X_test, y_train, y_test, df = prepare_data(ticker) 


    # Создание и обучение модели (ElasticNet)
    model = StockPriceModel(alpha=0.001 , l1_ratio=0.8 , max_iter=10000)
    model.fit(X_train, y_train)

    
    # Предсказание на тестовом наборе
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("ElasticNet — тестовый набор")
    print(f"MSE: {mse:.4f}")
    print(f"R2 : {r2:.4f}")

    # График реальные vs предсказанные цены
    plt.figure(figsize=(12,6))
    plt.plot(y_test.values, label='Реальные цены')
    plt.plot(y_pred, label='Предсказанные цены')
    plt.title(f'{ticker} — Реальные vs Предсказанные цены')
    plt.xlabel('Время')
    plt.ylabel('Цена')
    plt.legend()
    plt.grid(True)
    plt.show()

    
    # Прогноз на следующий день
    print("\nПрогноз на следующий день:")

    # Берём последний день из X_test
    X_last = X_test.iloc[-1:].copy()
    next_day_price = model.predict(X_last)[0]

    print(f"День +1: ${next_day_price:.2f}")

    # График прогнозной цены
    plt.figure(figsize=(6,4))
    plt.plot([next_day_price], marker='o', linestyle='-', color='orange')
    plt.title(f'{ticker} — Прогноз на следующий день')
    plt.xlabel('День')
    plt.ylabel('Прогнозируемая цена ($)')
    plt.xticks([0], ['День +1'])
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.2f}'))
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
