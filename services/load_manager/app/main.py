"""
Load Manager Service — FastAPI application

Combines peak detection and load management strategies to provide
real-time risk assessment and actionable recommendations.

Endpoints:
- GET /risk-assessment   — current peak risk level with reasoning
- GET /recommendations   — active load management recommendations
- GET /health            — health check
"""
import os
import sys
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.logging_config import setup_logging

from app.peak_detector import PeakDetector
from app.strategies import DemandResponseStrategy, LoadShiftingStrategy

logger = setup_logging("load_manager")

# Configuration
MAX_CAPACITY_KW = float(os.getenv("MAX_STATION_CAPACITY_KW", "500.0"))
INGESTION_URL = os.getenv("INGESTION_SERVICE_URL", "http://ingestion:8000")
FORECAST_URL = os.getenv("FORECAST_SERVICE_URL", "http://forecast:8001")

# Initialize components
peak_detector = PeakDetector(max_capacity_kw=MAX_CAPACITY_KW)
demand_response = DemandResponseStrategy(deferral_pct=0.30)
load_shifting = LoadShiftingStrategy(low_load_threshold_pct=0.40)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Load Manager starting (capacity={MAX_CAPACITY_KW} kW)")
    yield
    logger.info("Load Manager shutting down")


app = FastAPI(
    title="EV Charging Load Manager",
    description="Peak risk detection and load management recommendations",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def fetch_current_load() -> dict:
    """Fetch current load from ingestion service."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{INGESTION_URL}/current-load")
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        logger.error(f"Failed to fetch current load: {e}")
        return {"total_load_kw": 0.0, "num_active_stations": 0}


async def fetch_forecast() -> dict:
    """Fetch forecast from forecast service."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{FORECAST_URL}/forecast", params={"model": "lstm", "horizon": 96})
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        logger.error(f"Failed to fetch forecast: {e}")
        return {"predictions": [], "timestamps": []}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "load_manager",
        "capacity_kw": MAX_CAPACITY_KW,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/risk-assessment")
async def risk_assessment():
    """Assess current peak risk level."""
    current = await fetch_current_load()
    forecast = await fetch_forecast()
    
    current_load = float(current.get("total_load_kw", 0))
    
    # Get peak from forecast
    forecast_peak = None
    predictions = forecast.get("predictions", [])
    if predictions:
        forecast_peak = max(predictions)
    
    risk = peak_detector.classify(current_load, forecast_peak)
    risk["num_active_stations"] = current.get("num_active_stations", 0)
    
    return risk


@app.get("/recommendations")
async def recommendations():
    """Get active load management recommendations."""
    current = await fetch_current_load()
    forecast = await fetch_forecast()
    
    current_load = float(current.get("total_load_kw", 0))
    predictions = forecast.get("predictions", [])
    timestamps = forecast.get("timestamps", [])
    
    # Get risk level first
    forecast_peak = max(predictions) if predictions else None
    risk = peak_detector.classify(current_load, forecast_peak)
    risk_level = risk["risk_level"]
    
    recs = []
    
    # Check demand response
    dr_rec = demand_response.evaluate(risk_level, current_load, MAX_CAPACITY_KW)
    if dr_rec:
        recs.append(dr_rec)
    
    # Check load shifting
    ls_rec = load_shifting.evaluate(risk_level, predictions, timestamps, MAX_CAPACITY_KW)
    if ls_rec:
        recs.append(ls_rec)
    
    # If no recommendations, add info message
    if not recs:
        recs.append({
            "strategy": "NONE",
            "urgency": "INFO",
            "action": "System operating within normal parameters. No action required.",
            "reason": f"Load at {current_load:.1f} kW ({risk_level} risk)",
            "timestamp": datetime.utcnow().isoformat(),
        })
    
    return {
        "risk_level": risk_level,
        "recommendations": recs,
        "generated_at": datetime.utcnow().isoformat(),
    }
