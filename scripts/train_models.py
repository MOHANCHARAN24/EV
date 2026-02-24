"""
Model Training Script — Offline batch training for all models

Usage:
    python scripts/train_models.py

This script:
1. Generates synthetic data (if not already present)
2. Preprocesses and splits data temporally
3. Trains baseline, ARIMA, and LSTM models
4. Evaluates all models on the test set
5. Saves trained models and evaluation results
"""
import os
import sys
import json
import time

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "services", "forecast"))

import numpy as np
import pandas as pd

from app.preprocessing import load_and_preprocess, create_feature_matrix, temporal_train_test_split, get_power_series
from app.models.baseline import BaselineModel
from app.models.arima_model import ARIMAModel
from app.models.lstm_model import LSTMModel


DATA_FILE = os.path.join(PROJECT_ROOT, "data", "synthetic", "charging_data.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "services", "forecast", "trained_models")
RESULTS_FILE = os.path.join(PROJECT_ROOT, "services", "forecast", "trained_models", "evaluation_results.json")

HORIZON = 96  # 24 hours ahead


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Step 1: Generate data if needed
    if not os.path.exists(DATA_FILE):
        print("=" * 60)
        print("STEP 1: Generating synthetic data...")
        print("=" * 60)
        sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
        from generate_data import main as gen_main
        gen_main()
    else:
        print(f"Data file found: {DATA_FILE}")

    # Step 2: Preprocess
    print("\n" + "=" * 60)
    print("STEP 2: Preprocessing data...")
    print("=" * 60)
    df = load_and_preprocess(DATA_FILE)
    print(f"Aggregated dataset: {len(df)} timestamps")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Total power stats: mean={df['total_power_kw'].mean():.1f} kW, "
          f"max={df['total_power_kw'].max():.1f} kW")

    power_series = get_power_series(df)
    features = create_feature_matrix(df)
    
    # Temporal split: 80% train, 20% test
    train_features, test_features = temporal_train_test_split(features, test_ratio=0.2)
    train_power = power_series[:len(train_features)]
    test_power = power_series[len(train_features):len(train_features) + HORIZON]

    print(f"Train: {len(train_features)} samples, Test: {len(test_features)} samples")
    print(f"Evaluation horizon: {HORIZON} steps ({HORIZON * 15 / 60:.0f} hours)")

    results = {}

    # Step 3: Baseline model
    print("\n" + "=" * 60)
    print("STEP 3: Training Baseline (Persistence) model...")
    print("=" * 60)
    t0 = time.time()
    baseline = BaselineModel()
    baseline_pred = baseline.predict(train_power, HORIZON)
    baseline_metrics = baseline.evaluate(test_power, baseline_pred)
    baseline_time = time.time() - t0
    baseline_metrics["training_time_s"] = round(baseline_time, 3)
    results["baseline"] = baseline_metrics
    print(f"  RMSE: {baseline_metrics['rmse']:.2f} kW")
    print(f"  MAE:  {baseline_metrics['mae']:.2f} kW")
    print(f"  Time: {baseline_time:.3f}s")

    # Step 4: ARIMA model
    print("\n" + "=" * 60)
    print("STEP 4: Training ARIMA model...")
    print("=" * 60)
    t0 = time.time()
    arima = ARIMAModel(seasonal_period=96)
    arima.train(train_power, max_samples=1000)
    arima_pred = arima.predict(HORIZON)
    arima_metrics = arima.evaluate(test_power, arima_pred)
    arima_time = time.time() - t0
    arima_metrics["training_time_s"] = round(arima_time, 3)
    results["arima"] = arima_metrics
    arima.save(os.path.join(MODELS_DIR, "arima_model.pkl"))
    print(f"  RMSE: {arima_metrics['rmse']:.2f} kW")
    print(f"  MAE:  {arima_metrics['mae']:.2f} kW")
    print(f"  Time: {arima_time:.3f}s")
    print(f"  Saved to: {MODELS_DIR}/arima_model.pkl")

    # Step 5: LSTM model
    print("\n" + "=" * 60)
    print("STEP 5: Training LSTM model...")
    print("=" * 60)
    t0 = time.time()
    lstm = LSTMModel(
        lookback=96,
        horizon=HORIZON,
        hidden_size=64,
        num_layers=2,
        learning_rate=0.001,
        epochs=50,
        batch_size=32,
        patience=7,
    )
    lstm.train(train_features, val_split=0.15)
    
    # Predict using the last `lookback` steps of training data
    lstm_input = train_features[-lstm.lookback:]
    lstm_pred = lstm.predict(lstm_input)
    lstm_metrics = lstm.evaluate(test_power, lstm_pred)
    lstm_time = time.time() - t0
    lstm_metrics["training_time_s"] = round(lstm_time, 3)
    results["lstm"] = lstm_metrics
    lstm.save(os.path.join(MODELS_DIR, "lstm_model.pt"))
    print(f"  RMSE: {lstm_metrics['rmse']:.2f} kW")
    print(f"  MAE:  {lstm_metrics['mae']:.2f} kW")
    print(f"  Time: {lstm_time:.3f}s")
    print(f"  Saved to: {MODELS_DIR}/lstm_model.pt")

    # Step 6: Comparison
    print("\n" + "=" * 60)
    print("STEP 6: Model Comparison")
    print("=" * 60)
    print(f"{'Model':<15} {'RMSE (kW)':<12} {'MAE (kW)':<12} {'Train Time (s)':<15}")
    print("-" * 55)
    for name, metrics in results.items():
        print(f"{name:<15} {metrics['rmse']:<12.2f} {metrics['mae']:<12.2f} {metrics['training_time_s']:<15.3f}")
    
    # Determine best model
    best = min(results.items(), key=lambda x: x[1]["rmse"])
    results["best_model"] = best[0]
    results["evaluation_horizon_steps"] = HORIZON
    results["evaluation_horizon_hours"] = HORIZON * 15 / 60
    
    print(f"\nBest model: {best[0]} (RMSE={best[1]['rmse']:.2f} kW)")

    # Check that models beat baseline
    if results.get("lstm", {}).get("rmse", float("inf")) < results["baseline"]["rmse"]:
        print("✓ LSTM beats baseline")
    else:
        print("⚠ LSTM did NOT beat baseline — investigate")

    if results.get("arima", {}).get("rmse", float("inf")) < results["baseline"]["rmse"]:
        print("✓ ARIMA beats baseline")
    else:
        print("⚠ ARIMA did NOT beat baseline — investigate")

    # Save results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
