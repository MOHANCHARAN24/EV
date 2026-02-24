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

    def evaluate(self, actual: List[float], predicted: List[float]) -> Dict[str, float]:
        """Calculate RMSE and MAE."""
        actual = np.array(actual)
        predicted = np.array(predicted[:len(actual)])
        
        rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
        mae = float(np.mean(np.abs(actual - predicted)))
        
        return {"rmse": rmse, "mae": mae, "model": self.name}
