"""
Naïve Baseline Model — Persistence Forecast

Predicts future values as the last observed value repeated forward.
This is the simplest possible forecast and establishes the error floor
that any real model must beat.

Trade-off: Zero computational cost, but cannot capture trends or seasonality.
In production: Would be replaced, but kept as a regression check.
"""
import numpy as np
from typing import List, Dict


class BaselineModel:
    """Persistence forecast: repeat last value for all future steps."""

    def __init__(self):
        self.name = "baseline_persistence"
        self.last_value = None

    def predict(self, history: List[float], horizon: int) -> List[float]:
        """Generate forecast by repeating the last observed value.
        
        Args:
            history: Historical power values (kW)
            horizon: Number of future steps to predict
            
        Returns:
            List of predicted values
        """
        if not history:
            return [0.0] * horizon
        
        self.last_value = history[-1]
        return [self.last_value] * horizon

    def predict_with_interval(self, history: List[float], horizon: int) -> dict:
        """Predict with confidence intervals based on historical volatility."""
        preds = self.predict(history, horizon)
        
        # Calculate recent volatility
        if len(history) > 1:
            diffs = np.diff(history[-96:]) # last 24 hours
            std_dev = float(np.std(diffs)) if len(diffs) > 0 else 1.0
        else:
            std_dev = 1.0
            
        # Error grows with square root of time
        margins = 1.96 * std_dev * np.sqrt(np.arange(1, horizon + 1))
        
        lower = [max(0.0, float(p - m)) for p, m in zip(preds, margins)]
        upper = [float(p + m) for p, m in zip(preds, margins)]
        
        return {
            "predictions": preds,
            "confidence_low": lower,
            "confidence_high": upper
        }

    def evaluate(self, actual: List[float], predicted: List[float]) -> Dict[str, float]:
        """Calculate RMSE and MAE."""
        actual = np.array(actual)
        predicted = np.array(predicted[:len(actual)])
        
        rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
        mae = float(np.mean(np.abs(actual - predicted)))
        
        return {"rmse": rmse, "mae": mae, "model": self.name}
