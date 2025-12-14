import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet 
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

class StockPriceModel:
    def __init__(self, alpha=0.01, max_iter=5000, l1_ratio=0.8):
        """
        alpha: коэффициент регуляризации ElasticNet
        l1_ratio: соотношение L1 и L2 регуляризации
        max_iter: макс. число итераций
        """
        self.alpha = alpha
        self.max_iter = max_iter
        self.l1_ratio = l1_ratio
        self.pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('elasticnet', ElasticNet(alpha=self.alpha, max_iter=self.max_iter, l1_ratio=self.l1_ratio))
        ])

    def fit(self, X, y):
        """Обучение модели"""
        self.pipeline.fit(X, y)
        return self

    def predict(self, X):
        """Предсказание"""
        return self.pipeline.predict(X)

    def score(self, X, y):
        """Метрики: R2, MSE, RMSE, MAE, MAPE"""
        y_pred = self.predict(X)
        r2   = r2_score(y, y_pred)
        mse  = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        mae  = mean_absolute_error(y, y_pred)
        mape = np.mean(np.abs((y - y_pred) / y)) * 100

        print(f"R2   : {r2:.4f}")
        print(f"MSE  : {mse:.4f}")
        print(f"RMSE : {rmse:.4f}")
        print(f"MAE  : {mae:.4f}")
        print(f"MAPE : {mape:.2f}%")
        
        return r2

    def get_params(self):
        """Возвращает параметры модели"""
        return {'alpha': self.alpha, 'l1_ratio': self.l1_ratio, 'max_iter': self.max_iter}
