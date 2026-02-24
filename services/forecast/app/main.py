"""
Forecast Service — FastAPI application

Provides ML-powered load forecasting endpoints.
Loads trained models at startup and serves predictions.

Endpoints:
- GET /forecast       — get load forecast for requested horizon
- GET /model-metrics  — get evaluation metrics for all models
- GET /health         — health check
"""
import os
import sys
import json
from datetime import datetime, timedelta
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.logging_config import setup_logging

from app.models.baseline import BaselineModel
from app.models.arima_model import ARIMAModel
from app.models.lstm_model import LSTMModel

logger = setup_logging("forecast")

# Paths
MODELS_DIR = os.getenv("MODELS_DIR", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trained_models"
))
RESULTS_FILE = os.path.join(MODELS_DIR, "evaluation_results.json")
INGESTION_URL = os.getenv("INGESTION_SERVICE_URL", "http://localhost:8000")

# Model instances
baseline_model = BaselineModel()
arima_model = ARIMAModel()
lstm_model = LSTMModel()
models_loaded = False


def load_models():
    """Load trained models from disk."""
    global models_loaded
    
    arima_path = os.path.join(MODELS_DIR, "arima_model.pkl")
    lstm_path = os.path.join(MODELS_DIR, "lstm_model.pt")
    
    if os.path.exists(arima_path):
        try:
            arima_model.load(arima_path)
            logger.info("ARIMA model loaded")
        except Exception as e:
            logger.warning(f"Failed to load ARIMA model: {e}")
    else:
        logger.warning(f"ARIMA model not found at {arima_path}")

    if os.path.exists(lstm_path):
        try:
            lstm_model.load(lstm_path)
            logger.info("LSTM model loaded")
        except Exception as e:
            logger.warning(f"Failed to load LSTM model: {e}")
    else:
        logger.warning(f"LSTM model not found at {lstm_path}")
    
    models_loaded = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    logger.info("Forecast service starting — loading models...")
    load_models()
    yield
    logger.info("Forecast service shutting down")


app = FastAPI(
    title="EV Charging Forecast Service",
    description="ML-powered load forecasting for EV charging stations",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ForecastResponse(BaseModel):
    model: str
    generated_at: str
    horizon_steps: int
    horizon_hours: float
    predictions: list
    timestamps: list


async def fetch_latest_data(n: int = 96):
    """Fetch latest aggregate data from ingestion service."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{INGESTION_URL}/latest", params={"n": n})
            resp.raise_for_status()
            return resp.json().get("data", [])
    except Exception as e:
        logger.error(f"Failed to fetch data from ingestion service: {e}")
        return []


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "forecast",
        "models_loaded": models_loaded,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/forecast", response_model=ForecastResponse)
async def get_forecast(
    model: str = Query("lstm", description="Model to use: baseline, arima, lstm"),
    horizon: int = Query(96, ge=1, le=672, description="Forecast steps (each step = 15min)"),
):
    """Generate load forecast using the specified model."""
    # Fetch recent data
    history = await fetch_latest_data(n=max(96, horizon))
    
    if not history:
        raise HTTPException(status_code=503, detail="No historical data available")
    
    # Extract power series
    power_series = [float(d.get("total_power_kw", 0)) for d in history]
    
    now = datetime.utcnow()
    
    try:
        if model == "baseline":
            predictions = baseline_model.predict(power_series, horizon)
        
        elif model == "arima":
            if arima_model.model is None:
                # Quick fit on available data
                arima_model.train(power_series)
            predictions = arima_model.predict(horizon)
        
        elif model == "lstm":
            if lstm_model.model is None:
                raise HTTPException(status_code=503, detail="LSTM model not trained")
            
            # Build feature matrix from history
            hours = [int(d.get("hour_of_day", 0)) for d in history]
            is_weekend = [bool(d.get("is_weekend", False)) for d in history]
            temps = [float(d.get("avg_temperature_c", 20.0)) for d in history]
            
            features = lstm_model.prepare_features(power_series, hours, is_weekend, temps)
            predictions = lstm_model.predict(features)
            
            # If horizon differs from model's built-in horizon, truncate or extend
            if len(predictions) > horizon:
                predictions = predictions[:horizon]
            elif len(predictions) < horizon:
                # Extend with last predicted value
                predictions.extend([predictions[-1]] * (horizon - len(predictions)))
        
        else:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model}")
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Forecast error ({model}): {e}")
        raise HTTPException(status_code=500, detail=f"Forecast failed: {str(e)}")

    # Generate future timestamps (15-min intervals)
    timestamps = [(now + timedelta(minutes=15 * i)).isoformat() for i in range(len(predictions))]

    return ForecastResponse(
        model=model,
        generated_at=now.isoformat(),
        horizon_steps=len(predictions),
        horizon_hours=len(predictions) * 15 / 60,
        predictions=predictions,
        timestamps=timestamps,
    )


@app.get("/model-metrics")
async def model_metrics():
    """Get evaluation metrics from training results."""
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r") as f:
            return json.load(f)
    return {"message": "No evaluation results found. Run training first."}
