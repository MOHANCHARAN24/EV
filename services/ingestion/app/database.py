"""Database connection and operations — PostgreSQL via psycopg2."""
import os
import sys
from contextlib import contextmanager
from typing import List, Dict, Any, Optional
from datetime import datetime

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.logging_config import setup_logging

logger = setup_logging("ingestion.db")

# --- Connection config ---
DB_HOST = os.getenv("POSTGRES_HOST", "127.0.0.1")
DB_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
DB_NAME = os.getenv("POSTGRES_DB", "ev_charging")
DB_USER = os.getenv("POSTGRES_USER", "postgres")
DB_PASS = os.getenv("POSTGRES_PASSWORD", "MOHANCHARAN")


def _get_conn():
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASS,
    )


def _init_db():
    """Create tables and indexes if they don't exist."""
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS charging_data (
                    id          SERIAL PRIMARY KEY,
                    timestamp   TEXT NOT NULL,
                    station_id  TEXT NOT NULL,
                    power_kw    REAL NOT NULL,
                    temperature_c REAL,
                    is_weekend  INTEGER NOT NULL DEFAULT 0,
                    hour_of_day INTEGER NOT NULL,
                    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_charging_ts
                ON charging_data(timestamp)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_charging_station
                ON charging_data(station_id)
            """)
        conn.commit()
        logger.info(f"PostgreSQL database initialized — {DB_NAME}@{DB_HOST}:{DB_PORT}")
    finally:
        conn.close()


# Initialize on import
_init_db()


@contextmanager
def get_cursor():
    """Context manager that yields a psycopg2 cursor and handles commit/rollback."""
    conn = _get_conn()
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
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

        psycopg2.extras.execute_many(
            cur,
            """INSERT INTO charging_data
               (timestamp, station_id, power_kw, temperature_c, is_weekend, hour_of_day)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            values,
        )
        return len(values)


def get_current_load() -> Dict[str, Any]:
    """Get the most recent load reading for each station."""
    with get_cursor() as cur:
        cur.execute("SELECT timestamp FROM charging_data ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        if not row:
            return {
                "timestamp": datetime.utcnow().isoformat(),
                "total_load_kw": 0.0,
                "num_active_stations": 0,
                "per_station": {},
            }

        latest = row["timestamp"]

        cur.execute(
            """SELECT station_id, power_kw
               FROM charging_data
               WHERE timestamp = %s
               ORDER BY station_id""",
            (latest,)
        )
        rows = cur.fetchall()

        per_station = {r["station_id"]: r["power_kw"] for r in rows}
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
                       SUM(power_kw)            AS total_power_kw,
                       COUNT(DISTINCT station_id) AS num_stations,
                       AVG(temperature_c)        AS avg_temperature_c
                FROM charging_data
                WHERE 1=1
            """
        else:
            query = """
                SELECT timestamp, station_id, power_kw, temperature_c, is_weekend, hour_of_day
                FROM charging_data
                WHERE 1=1
            """

        params: list = []
        if start:
            query += " AND timestamp >= %s"
            params.append(start.isoformat())
        if end:
            query += " AND timestamp <= %s"
            params.append(end.isoformat())
        if station_id and not aggregate:
            query += " AND station_id = %s"
            params.append(station_id)

        if aggregate:
            query += " GROUP BY timestamp ORDER BY timestamp DESC LIMIT %s"
        else:
            query += " ORDER BY timestamp DESC LIMIT %s"

        params.append(limit)
        cur.execute(query, params)
        return [dict(r) for r in cur.fetchall()]


def get_latest_n_aggregate(n: int = 96) -> List[Dict[str, Any]]:
    """Get the latest N aggregate data points (chronological order)."""
    with get_cursor() as cur:
        cur.execute(
            """SELECT timestamp,
                      SUM(power_kw)     AS total_power_kw,
                      AVG(temperature_c) AS avg_temperature_c,
                      MAX(is_weekend)   AS is_weekend,
                      MIN(hour_of_day)  AS hour_of_day
               FROM charging_data
               GROUP BY timestamp
               ORDER BY timestamp DESC
               LIMIT %s""",
            (n,)
        )
        rows = [dict(r) for r in cur.fetchall()]
        rows.reverse()  # Return in chronological order
        return rows
