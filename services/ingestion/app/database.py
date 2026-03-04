"""Database connection and operations — SQLite for local dev, PostgreSQL for Docker."""
import sqlite3
import os
import sys
from contextlib import contextmanager
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.logging_config import setup_logging

logger = setup_logging("ingestion.db")

# Use SQLite for local, PostgreSQL for Docker
DB_MODE = os.getenv("DB_MODE", "sqlite")
SQLITE_PATH = os.getenv("SQLITE_PATH", os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "data", "ev_charging.db"
))


def _init_sqlite():
    """Create SQLite tables if they don't exist."""
    os.makedirs(os.path.dirname(SQLITE_PATH), exist_ok=True)
    conn = sqlite3.connect(SQLITE_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS charging_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            station_id TEXT NOT NULL,
            power_kw REAL NOT NULL,
            temperature_c REAL,
            is_weekend INTEGER NOT NULL DEFAULT 0,
            hour_of_day INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_charging_ts ON charging_data(timestamp)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_charging_station ON charging_data(station_id)
    """)
    conn.commit()
    conn.close()
    logger.info(f"SQLite database initialized at {SQLITE_PATH}")


# Initialize on import
_init_sqlite()


def get_connection():
    """Get a SQLite connection with row factory."""
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def get_cursor():
    """Context manager for database cursor."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def insert_charging_data(data_points: List[Dict[str, Any]]) -> int:
    """Bulk insert charging data points."""
    if not data_points:
        return 0

    with get_cursor() as cur:
        values = []
        for dp in data_points:
            values.append((
                str(dp["timestamp"]),
                dp["station_id"],
                float(dp["power_kw"]),
                float(dp.get("temperature_c", 0)) if dp.get("temperature_c") is not None else None,
                1 if dp.get("is_weekend", False) else 0,
                int(dp.get("hour_of_day", 0)),
            ))

        cur.executemany(
            """INSERT INTO charging_data
               (timestamp, station_id, power_kw, temperature_c, is_weekend, hour_of_day)
               VALUES (?, ?, ?, ?, ?, ?)""",
            values,
        )
        return len(values)


def get_current_load() -> Dict[str, Any]:
    """Get the most recent load reading for each station."""
    with get_cursor() as cur:
        # Use ORDER BY id DESC to get the truly most-recently simulated timestamp
        cur.execute("SELECT timestamp FROM charging_data ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        if not row or not row[0]:
            return {"timestamp": datetime.utcnow().isoformat(), "total_load_kw": 0.0,
                    "num_active_stations": 0, "per_station": {}}

        latest = row[0]

        cur.execute(
            """SELECT station_id, power_kw, timestamp
               FROM charging_data
               WHERE timestamp = ?
               ORDER BY station_id""",
            (latest,)
        )
        rows = cur.fetchall()

        per_station = {}
        for r in rows:
            per_station[r[0]] = r[1]
        
        total = sum(per_station.values())

        return {
            "timestamp": latest,
            "total_load_kw": round(total, 2),
            "num_active_stations": len([v for v in per_station.values() if v > 0]),
            "per_station": per_station,
        }


def get_history(
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    station_id: Optional[str] = None,
    aggregate: bool = True,
    limit: int = 1000,
) -> List[Dict[str, Any]]:
    """Get historical charging data."""
    with get_cursor() as cur:
        if aggregate:
            query = """
                SELECT timestamp,
                       SUM(power_kw) as total_power_kw,
                       COUNT(DISTINCT station_id) as num_stations,
                       AVG(temperature_c) as avg_temperature_c
                FROM charging_data
                WHERE 1=1
            """
        else:
            query = """
                SELECT timestamp, station_id, power_kw, temperature_c, is_weekend, hour_of_day
                FROM charging_data
                WHERE 1=1
            """

        params = []
        if start:
            query += " AND timestamp >= ?"
            params.append(start.isoformat())
        if end:
            query += " AND timestamp <= ?"
            params.append(end.isoformat())
        if station_id and not aggregate:
            query += " AND station_id = ?"
            params.append(station_id)

        if aggregate:
            query += " GROUP BY timestamp ORDER BY timestamp DESC LIMIT ?"
        else:
            query += " ORDER BY timestamp DESC LIMIT ?"

        params.append(limit)
        cur.execute(query, params)

        columns = [desc[0] for desc in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def get_latest_n_aggregate(n: int = 96) -> List[Dict[str, Any]]:
    """Get the latest N aggregate data points."""
    with get_cursor() as cur:
        cur.execute(
            """SELECT timestamp,
                      SUM(power_kw) as total_power_kw,
                      AVG(temperature_c) as avg_temperature_c,
                      MAX(is_weekend) as is_weekend,
                      MIN(hour_of_day) as hour_of_day
               FROM charging_data
               GROUP BY timestamp
               ORDER BY timestamp DESC
               LIMIT ?""",
            (n,)
        )
        columns = [desc[0] for desc in cur.description]
        rows = [dict(zip(columns, row)) for row in cur.fetchall()]
        rows.reverse()  # Chronological order
        return rows
