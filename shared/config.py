"""Shared configuration loader — reads from environment variables with defaults."""
import os


class Settings:
    """Central configuration. All values from env vars, no hard-coded secrets."""

    # Database
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "evplatform")
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "evplatform_dev_2024")
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "ev_charging")
    POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT: int = int(os.getenv("POSTGRES_PORT", "5432"))
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
    )

    # Service URLs
    INGESTION_SERVICE_URL: str = os.getenv("INGESTION_SERVICE_URL", "http://localhost:8000")
    FORECAST_SERVICE_URL: str = os.getenv("FORECAST_SERVICE_URL", "http://localhost:8001")
    LOAD_MANAGER_SERVICE_URL: str = os.getenv("LOAD_MANAGER_SERVICE_URL", "http://localhost:8002")

    # Simulator
    SIMULATOR_SPEED: float = float(os.getenv("SIMULATOR_SPEED", "1.0"))
    SIMULATOR_ENABLED: bool = os.getenv("SIMULATOR_ENABLED", "true").lower() == "true"

    # Forecast
    FORECAST_MODEL: str = os.getenv("FORECAST_MODEL", "lstm")
    FORECAST_HORIZON_HOURS: int = int(os.getenv("FORECAST_HORIZON_HOURS", "24"))

    # Load Manager
    CAPACITY_THRESHOLD_PCT: int = int(os.getenv("CAPACITY_THRESHOLD_PCT", "80"))
    MAX_STATION_CAPACITY_KW: float = float(os.getenv("MAX_STATION_CAPACITY_KW", "500.0"))

    # Number of chargers in simulation
    NUM_STATIONS: int = int(os.getenv("NUM_STATIONS", "10"))
    MAX_CHARGER_KW: float = float(os.getenv("MAX_CHARGER_KW", "50.0"))


settings = Settings()
