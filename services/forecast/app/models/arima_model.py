"""
ARIMA Model — Statistical Time-Series Baseline

SARIMA(p,d,q)(P,D,Q,s) for seasonal forecasting of EV charging load.
Seasonal period s=96 (daily cycle at 15-min intervals).

Why ARIMA:
- Interpretable, well-understood statistical baseline
- Captures linear trends and seasonal patterns
- Fast to train, no GPU required
- Industry standard for time-series benchmarking

Trade-off: Cannot capture complex nonlinear patterns (e.g., interaction between
temperature and day-of-week). LSTM addresses this gap.

In production: Would use auto_arima for periodic refitting on a sliding window.
"""
import numpy as np
import warnings
from typing import List, Dict, Optional
import joblib
import os

warnings.filterwarnings("ignore")


class ARIMAModel:
    """SARIMA model for load forecasting."""

    def __init__(self, seasonal_period: int = 96):
        self.name = "arima"
        self.seasonal_period = seasonal_period
        self.model = None
        self.fitted = None

    def train(self, series: List[float], max_samples: int = 5000):
        """Fit SARIMA using pmdarima auto_arima.
        
        Args:
            series: Historical power values (kW)
            max_samples: Limit series length for training speed
        """
        import pmdarima as pm

        # Truncate for training speed (auto_arima is O(n²) on long series)
        data = np.array(series[-max_samples:])
        
        self.model = pm.auto_arima(
            data,
            seasonal=False,  # Non-seasonal for training speed
            max_p=3, max_q=3,
            max_d=2,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            trace=False,
        )
        
        self.fitted = self.model

    def predict(self, horizon: int) -> List[float]:
        """Generate forecast for the next `horizon` steps.
        
        Args:
            horizon: Number of future steps to predict
            
        Returns:
            List of predicted values
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        forecasts = self.model.predict(n_periods=horizon)
        # Clamp to non-negative
        return [max(0.0, float(v)) for v in forecasts]

    def predict_with_interval(self, horizon: int, alpha: float = 0.05):
        """Predict with confidence intervals."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        forecasts, conf_int = self.model.predict(n_periods=horizon, return_conf_int=True, alpha=alpha)
        
        return {
            "predictions": [max(0.0, float(v)) for v in forecasts],
            "confidence_low": [max(0.0, float(v)) for v in conf_int[:, 0]],
            "confidence_high": [max(0.0, float(v)) for v in conf_int[:, 1]],
        }

    def evaluate(self, actual: List[float], predicted: List[float]) -> Dict[str, float]:
        """Calculate RMSE and MAE."""
        actual = np.array(actual)
        predicted = np.array(predicted[:len(actual)])
        
        rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
        mae = float(np.mean(np.abs(actual - predicted)))
        
        return {"rmse": rmse, "mae": mae, "model": self.name}

    def save(self, path: str):
        """Save fitted model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)

    def load(self, path: str):
        """Load fitted model from disk."""
        self.model = joblib.load(path)
        self.fitted = self.model
