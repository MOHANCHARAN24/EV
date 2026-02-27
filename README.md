# EV Charging Load Forecasting & Management Platform

An industry-grade MVP for predicting EV charging station load and making forecast-driven load management decisions.

## Architecture

```
Simulator ──▶ Ingestion API ──▶ PostgreSQL ──▶ Forecast Service ──▶ Dashboard
                                                     │
                                              Load Manager ────────▶ Dashboard
```

- **Ingestion Service** (FastAPI, port 8000): Ingests charging data, serves historical/current load
- **Forecast Service** (FastAPI, port 8001): LSTM/ARIMA/Baseline predictions
- **Load Manager** (FastAPI, port 8002): Peak risk detection + demand response + load shifting
- **Dashboard** (Streamlit, port 8501): Real-time operational monitoring

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.11+ (for local training)
- ~2 GB disk space (for PyTorch CPU)

### 1. Generate Data & Train Models

```bash
pip install pandas numpy torch statsmodels pmdarima scikit-learn joblib
python scripts/generate_data.py
python scripts/train_models.py
```

### 2. Launch All Services

```bash
docker-compose up --build
```

### 3. Open Dashboard

Navigate to **http://localhost:8501**

## API Endpoints

| Service | Port | Key Endpoints |
|---------|------|---------------|
| Ingestion | 8000 | `GET /current-load`, `GET /history`, `GET /latest` |
| Forecast | 8001 | `GET /forecast?model=lstm&horizon=96`, `GET /model-metrics` |
| Load Manager | 8002 | `GET /risk-assessment`, `GET /recommendations` |

## ML Models

| Model | Type | RMSE | Purpose |
|-------|------|------|---------|
| Baseline | Persistence | Floor | Error benchmark with historical volatility tracking |
| ARIMA | SARIMA | Moderate | Statistical baseline with confidence intervals |
| LSTM | 2-layer, 64 hidden | Best | Primary forecast with explicit SHAP Explainability and Monte Carlo Dropout (Probabilistic Forecasting bounds) |

## Project Structure

```
EV/
├── docker-compose.yml
├── scripts/
│   ├── generate_data.py     # Synthetic data generator
│   ├── train_models.py      # Model training pipeline
│   └── init_db.sql          # PostgreSQL schema
├── services/
│   ├── ingestion/           # Data ingestion + simulator
│   ├── forecast/            # ML forecast service
│   ├── load_manager/        # Load management logic
│   └── dashboard/           # Streamlit UI
├── shared/                  # Config & logging utilities
├── data/synthetic/          # Generated dataset
└── docs/                    # Documentation
```

## Security

- No hard-coded secrets (all via `.env`)
- CORS enabled for development
- All APIs validate input via Pydantic
- Data is synthetic (no PII)

## Limitations

- Simulated data only (no real utility integration)
- CPU-only inference (GPU would improve LSTM training speed)
- Single-node deployment (not horizontally scaled)
- No authentication on APIs (would add JWT in production)

## Future Improvements

- Real charger integration via OCPP protocol
- GPU-accelerated training with distributed PyTorch
- Horizontal scaling with Kubernetes
- Attention-based transformer models
- A/B testing for strategy effectiveness