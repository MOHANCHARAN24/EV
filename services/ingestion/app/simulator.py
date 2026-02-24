"""Data replay simulator — replays synthetic CSV as pseudo-real-time data."""
import asyncio
import csv
import os
import sys
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.logging_config import setup_logging
from app.database import insert_charging_data

logger = setup_logging("ingestion.simulator")

DATA_FILE = os.getenv(
    "SIMULATOR_DATA_FILE",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
        "data", "synthetic", "charging_data.csv"
    )
)

# How many CSV rows to batch into one DB insert
BATCH_SIZE = 10  # 10 stations at same timestamp = 1 time step


class DataSimulator:
    """Replays synthetic CSV data into the database at configurable speed."""

    def __init__(self, speed: float = 1.0, enabled: bool = True):
        self.speed = speed  # 1.0 = 1 second per time step, 0.5 = 2x speed
        self.enabled = enabled
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._rows_sent = 0

    async def start(self):
        """Start the simulator background task."""
        if not self.enabled:
            logger.info("Simulator disabled via config")
            return
        
        if not os.path.exists(DATA_FILE):
            logger.warning(f"Data file not found: {DATA_FILE}. Simulator not starting.")
            return

        self._running = True
        self._task = asyncio.create_task(self._replay_loop())
        logger.info(f"Simulator started (speed={self.speed}x, file={DATA_FILE})")

    async def stop(self):
        """Stop the simulator."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info(f"Simulator stopped. Total rows sent: {self._rows_sent}")

    async def _replay_loop(self):
        """Main replay loop — reads CSV and inserts batches."""
        try:
            with open(DATA_FILE, "r") as f:
                reader = csv.DictReader(f)
                batch = []

                for row in reader:
                    if not self._running:
                        break

                    batch.append({
                        "timestamp": row["timestamp"],
                        "station_id": row["station_id"],
                        "power_kw": float(row["power_kw"]),
                        "temperature_c": float(row["temperature_c"]) if row.get("temperature_c") else None,
                        "is_weekend": row.get("is_weekend", "False").lower() == "true",
                        "hour_of_day": int(row.get("hour_of_day", 0)),
                    })

                    if len(batch) >= BATCH_SIZE:
                        try:
                            count = insert_charging_data(batch)
                            self._rows_sent += count
                            if self._rows_sent % 1000 == 0:
                                logger.info(f"Ingested {self._rows_sent:,} rows")
                        except Exception as e:
                            logger.error(f"Failed to insert batch: {e}")
                        
                        batch = []
                        await asyncio.sleep(self.speed)

                # Insert any remaining rows
                if batch:
                    try:
                        count = insert_charging_data(batch)
                        self._rows_sent += count
                    except Exception as e:
                        logger.error(f"Failed to insert final batch: {e}")

            logger.info(f"Simulator replay complete. Total rows: {self._rows_sent:,}")
            
        except asyncio.CancelledError:
            logger.info("Simulator cancelled")
        except Exception as e:
            logger.error(f"Simulator error: {e}")

    @property
    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "running": self._running,
            "rows_sent": self._rows_sent,
        }
