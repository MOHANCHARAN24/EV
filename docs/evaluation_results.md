# Evaluation Results

## Model Comparison (24-hour Forecast Horizon)

| Model | RMSE (kW) | MAE (kW) | Training Time | vs. Baseline |
|-------|-----------|----------|---------------|-------------|
| Baseline (Persistence) | 190.84 | 155.11 | 0.0s | — |
| ARIMA | 107.88 | 89.31 | 16.1s | **43.5% improvement** |
| **LSTM** | **26.71** | **18.40** | 867.7s | **86.0% improvement** |

## Analysis

### Best Model: LSTM
- **7.1× lower RMSE** than baseline
- **4.0× lower RMSE** than ARIMA
- Captures daily patterns, weekend effects, and temperature interactions
- Training time (867s) is acceptable for offline training
- Inference is sub-second (CPU)

### ARIMA Performance
- **43.5% improvement** over baseline
- Fast to train (16s)
- Cannot capture nonlinear multi-variate interactions
- Uses non-seasonal variant for training speed
- Suitable as a fallback model

### Baseline Context
- RMSE of 190.8 kW represents the error floor
- Any model worse than this is not useful
- Both ARIMA and LSTM convincingly beat the baseline

## Methodology
- **Evaluation horizon**: 96 steps (24 hours at 15-min intervals)
- **Data split**: 80% train / 20% test (temporal split, no data leakage)
- **Test set**: Last ~17 days of the 90-day dataset
- **Metrics**: RMSE (root mean squared error), MAE (mean absolute error)

## Key Observations
1. LSTM's deep learning approach captures complex patterns that linear ARIMA cannot
2. The significant gap between LSTM and ARIMA validates the choice of a neural approach
3. Training time trade-off (867s vs 16s) is acceptable for offline training
4. In production, LSTM would be retrained periodically (daily/weekly)
