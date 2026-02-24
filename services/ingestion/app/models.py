"""Pydantic models for the ingestion service."""
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class ChargingDataPoint(BaseModel):
    """A single charging data point from a station."""
    timestamp: datetime
    station_id: str = Field(..., min_length=1, max_length=20)
    power_kw: float = Field(..., ge=0)
    temperature_c: Optional[float] = None
    is_weekend: bool = False
    hour_of_day: int = Field(..., ge=0, le=23)


class ChargingDataBatch(BaseModel):
    """Batch of charging data points for bulk ingestion."""
    data: List[ChargingDataPoint]


class CurrentLoadResponse(BaseModel):
    """Aggregate current load across all stations."""
    timestamp: datetime
    total_load_kw: float
    num_active_stations: int
    per_station: dict


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    service: str
    timestamp: datetime
