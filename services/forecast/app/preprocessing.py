"""
Data Preprocessing for ML Models

Handles:
- Loading and cleaning raw data
- Feature engineering (cyclical time encoding, aggregation)
- Train/test splitting (temporal, not random)
- Normalization statistics
"""
import pandas as pd
import numpy as np
from typing import Tuple, Dict, List


def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    """Load raw CSV and prepare for modeling.
    
    Returns DataFrame with columns:
    [timestamp, total_power_kw, avg_temperature_c, is_weekend, hour_of_day]
    aggregated across all stations per timestamp.
    """
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    
    # Aggregate across stations per timestamp
    agg = df.groupby("timestamp").agg(
        total_power_kw=("power_kw", "sum"),
        avg_temperature_c=("temperature_c", "mean"),
        is_weekend=("is_weekend", "first"),
        hour_of_day=("hour_of_day", "first"),
    ).reset_index()
    
    agg = agg.sort_values("timestamp").reset_index(drop=True)
    return agg


def create_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Convert preprocessed DataFrame to feature matrix for LSTM.
    
    Features: [total_power_kw, hour_sin, hour_cos, is_weekend, temperature]
    """
    hours = df["hour_of_day"].values.astype(float)
    
    features = np.column_stack([
        df["total_power_kw"].values,
        np.sin(2 * np.pi * hours / 24),
        np.cos(2 * np.pi * hours / 24),
        df["is_weekend"].astype(float).values,
        df["avg_temperature_c"].values,
    ])
    
    return features


def temporal_train_test_split(
    data: np.ndarray, test_ratio: float = 0.2
) -> Tuple[np.ndarray, np.ndarray]:
    """Temporal split — last `test_ratio` fraction is test set.
    
    IMPORTANT: Never use random split for time-series; it leaks future info.
    """
    split_idx = int(len(data) * (1 - test_ratio))
    return data[:split_idx], data[split_idx:]


def get_power_series(df: pd.DataFrame) -> List[float]:
    """Extract aggregate power series as a flat list."""
    return df["total_power_kw"].tolist()
