# ML Methodology

## Problem Definition

**Task**: Multi-step time-series regression  
**Input**: Historical aggregate charging load (kW) + contextual features  
**Output**: Predicted load for the next 96 steps (24 hours at 15-min intervals)  
**Metric**: RMSE (primary), MAE (secondary)

## Model Pipeline

### 1. Preprocessing
- Aggregate across all stations per timestamp → single time series
- Feature engineering: cyclical hour encoding (sin/cos), weekend flag, temperature
- Temporal train/test split (80/20) — **never random split on time-series**

### 2. Baseline: Persistence Model
- Predicts: `y(t+k) = y(t)` for all k
- Purpose: Establishes error floor
- If LSTM doesn't beat this, the model is useless

### 3. ARIMA: Statistical Baseline
- Implementation: `pmdarima.auto_arima` with seasonal component
- Seasonal period: m=48 (12-hour practical approx of 96)
- Uses stepwise search for (p,d,q)(P,D,Q) order selection
- **Trade-off**: m=48 instead of m=96 for training speed. Full m=96 would take ~10x longer with marginal accuracy gain at MVP scale.

### 4. LSTM: Primary Model
- Architecture: 2-layer LSTM, 64 hidden units
- Lookback: 96 steps (24 hours)
- Horizon: 96 steps (24 hours)
- Features: [power_kw, hour_sin, hour_cos, is_weekend, temperature]
- Normalization: Z-score (per-feature mean/std)
- Optimizer: Adam, lr=0.001
- Regularization: Dropout 0.2, gradient clipping (max_norm=1.0)
- Early stopping: patience=7 epochs on validation loss
- **Why 2 layers**: Sufficient capacity for this data volume. 3+ layers risk overfitting on 90 days of data.

### 5. Model Selection

| Model | Strengths | Weaknesses |
|-------|-----------|------------|
| Baseline | Zero cost, no training | Cannot capture any pattern |
| ARIMA | Interpretable, fast | Linear only, no multivariate input |
| LSTM | Nonlinear, multivariate | Slower training, less interpretable |

**Production considerations**:
- LSTM is the primary model for accuracy
- ARIMA serves as a fallback if LSTM service fails
- Baseline is kept as a regression check (if LSTM perf drops below baseline, alert)

## What Would Change in Production

1. **More data**: 2+ years for seasonality capture
2. **Transformer models**: Temporal Fusion Transformer for interpretable attention
3. **Online learning**: Periodic retraining on sliding window
4. **Ensemble**: LSTM + ARIMA weighted blend
5. **Probabilistic forecasting**: Quantile regression for uncertainty
6. **Feature expansion**: Weather API, event calendars, utility price signals
