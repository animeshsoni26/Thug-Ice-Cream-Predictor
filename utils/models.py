from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np


class PredictionModel:
    """Handle model training and predictions"""

    def __init__(self):
        self.model = LinearRegression()
        self.is_trained = False
        self.metrics = {}

    def train(self, X, y):
        """Train the linear regression model"""
        self.model.fit(X, y)
        self.is_trained = True
        self._calculate_metrics(X, y)
        return self.metrics

    def predict(self, X):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def _calculate_metrics(self, X, y):
        """Calculate model performance metrics"""
        y_pred = self.model.predict(X)
        self.metrics = {
            'r2_score': float(r2_score(y, y_pred)),
            'mae': float(mean_absolute_error(y, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y, y_pred))),
            'samples': int(len(y)),
        }

    def explain_model(self):
        """Get model coefficients explanation"""
        if not self.is_trained:
            raise ValueError("Model not trained.")

        features = ['Temperature', 'Rainfall', 'Day of Week', 'Month']
        coefficients = self.model.coef_
        intercept = self.model.intercept_

        explanation = {
            'intercept': float(intercept),
            'coefficients': {
                feature: float(coef) for feature, coef in zip(features, coefficients)
            },
        }
        return explanation

    def get_metrics(self):
        """Get model metrics"""
        return self.metrics
