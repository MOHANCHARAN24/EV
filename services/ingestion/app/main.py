"""
Ingestion Service — FastAPI application

Endpoints:
- POST /ingest        — ingest a batch of charging data points
- GET  /current-load  — aggregate current load across all stations
- GET  /history       — historical data with optional filtering
- GET  /latest        — latest N aggregate data points (for ML input)
- GET  /health        — health check
- GET  /simulator/status — simulator status
"""
import os
import sys
from datetime import datetime, timedelta
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.logging_config import setup_logging

from app.models import ChargingDataBatch, ChargingDataPoint, HealthResponse
from app.database import insert_charging_data, get_current_load, get_history, get_latest_n_aggregate
from app.simulator import DataSimulator

logger = setup_logging("ingestion")

# Simulator instance
simulator = DataSimulator(
    speed=float(os.getenv("SIMULATOR_SPEED", "1.0")),
    enabled=os.getenv("SIMULATOR_ENABLED", "true").lower() == "true",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    logger.info("Ingestion service starting...")
    await simulator.start()
    yield
    logger.info("Ingestion service shutting down...")
    await simulator.stop()


app = FastAPI(
    title="EV Charging Ingestion Service",
    description="Ingests and serves EV charging station load data",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        service="ingestion",
        timestamp=datetime.utcnow(),
    )


@app.post("/ingest", status_code=201)
async def ingest_data(batch: ChargingDataBatch):
    """Ingest a batch of charging data points."""
    try:
        data_dicts = [dp.model_dump() for dp in batch.data]
        # Convert datetime to ISO format string for DB insertion
        for d in data_dicts:
            if isinstance(d["timestamp"], datetime):
                d["timestamp"] = d["timestamp"].isoformat()
        count = insert_charging_data(data_dicts)
        return {"status": "ok", "rows_inserted": count}
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/single", status_code=201)
async def ingest_single(data_point: ChargingDataPoint):
    """Ingest a single charging data point."""
    try:
        d = data_point.model_dump()
        if isinstance(d["timestamp"], datetime):
            d["timestamp"] = d["timestamp"].isoformat()
        count = insert_charging_data([d])
        return {"status": "ok", "rows_inserted": count}
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/current-load")
async def current_load():
    """Get aggregate current load across all stations."""
    try:
        return get_current_load()
    except Exception as e:
        logger.error(f"Error fetching current load: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history")
async def history(
    start: Optional[str] = Query(None, description="Start timestamp ISO format"),
    end: Optional[str] = Query(None, description="End timestamp ISO format"),
    station_id: Optional[str] = Query(None, description="Filter by station ID"),
    aggregate: bool = Query(True, description="Aggregate across stations"),
    limit: int = Query(1000, ge=1, le=10000),
):
    """Get historical charging data."""
    try:
        start_dt = datetime.fromisoformat(start) if start else None
        end_dt = datetime.fromisoformat(end) if end else None
        results = get_history(start_dt, end_dt, station_id, aggregate, limit)
        # Convert datetime objects to strings for JSON serialization
        for r in results:
            for k, v in r.items():
                if isinstance(v, datetime):
                    r[k] = v.isoformat()
        return {"data": results, "count": len(results)}
    except Exception as e:
        logger.error(f"Error fetching history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/latest")
async def latest_data(
    n: int = Query(96, ge=1, le=5000, description="Number of aggregate data points"),
):
    """Get latest N aggregate data points (used by forecast service)."""
    try:
        results = get_latest_n_aggregate(n)
        for r in results:
            for k, v in r.items():
                if isinstance(v, datetime):
                    r[k] = v.isoformat()
        return {"data": results, "count": len(results)}
    except Exception as e:
        logger.error(f"Error fetching latest data: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/simulator/status")
async def simulator_status():
    """Get simulator status."""
    return simulator.status
