"""
Synthetic EV Charging Data Generator

Generates realistic EV charging station load data based on published charging patterns:
- Weekday: Morning peak (7-9 AM commuter arrival), evening peak (5-8 PM return home)
- Weekend: Broader midday plateau (10 AM - 4 PM)
- Overnight: Low base load (11 PM - 5 AM)
- Seasonal variation via temperature correlation
- Random noise (±15%) for realism
- Occasional station outages (~2% probability per interval)

Output: CSV with columns [timestamp, station_id, power_kw, temperature_c, is_weekend, hour_of_day]
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Configuration
NUM_DAYS = 90
NUM_STATIONS = 10
INTERVAL_MINUTES = 15
INTERVALS_PER_DAY = 24 * 60 // INTERVAL_MINUTES  # 96
MAX_CHARGER_KW = 50.0  # Max power per charger
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "charging_data.csv")

# Reproducibility
np.random.seed(42)


def load_profile_weekday(hour: float) -> float:
    """Weekday load profile as fraction of max capacity (0-1).
    
    Based on typical EV charging patterns:
    - Morning commute peak: 7-9 AM
    - Midday moderate: 10 AM - 4 PM
    - Evening peak: 5-8 PM
    - Night low: 10 PM - 5 AM
    """
    if 0 <= hour < 5:
        return 0.08 + 0.02 * np.sin(hour * np.pi / 5)
    elif 5 <= hour < 7:
        return 0.08 + 0.30 * ((hour - 5) / 2)  # ramp up
    elif 7 <= hour < 9:
        return 0.65 + 0.15 * np.sin((hour - 7) * np.pi / 2)  # morning peak
    elif 9 <= hour < 11:
        return 0.55 - 0.10 * ((hour - 9) / 2)  # slight dip
    elif 11 <= hour < 16:
        return 0.45 + 0.05 * np.sin((hour - 11) * np.pi / 5)  # midday plateau
    elif 16 <= hour < 17:
        return 0.45 + 0.25 * ((hour - 16))  # ramp to evening
    elif 17 <= hour < 20:
        return 0.70 + 0.15 * np.sin((hour - 17) * np.pi / 3)  # evening peak
    elif 20 <= hour < 22:
        return 0.70 - 0.35 * ((hour - 20) / 2)  # wind down
    else:
        return 0.35 - 0.25 * ((hour - 22) / 2)  # night drop


def load_profile_weekend(hour: float) -> float:
    """Weekend load profile — broader midday usage, no commute spikes."""
    if 0 <= hour < 7:
        return 0.06 + 0.02 * np.sin(hour * np.pi / 7)
    elif 7 <= hour < 10:
        return 0.06 + 0.35 * ((hour - 7) / 3)  # gradual rise
    elif 10 <= hour < 16:
        return 0.45 + 0.10 * np.sin((hour - 10) * np.pi / 6)  # midday plateau
    elif 16 <= hour < 20:
        return 0.50 - 0.15 * ((hour - 16) / 4)  # gradual decline
    elif 20 <= hour < 22:
        return 0.35 - 0.15 * ((hour - 20) / 2)
    else:
        return 0.20 - 0.12 * ((hour - 22) / 2)


def generate_temperature(day_of_year: int, hour: float) -> float:
    """Simulate temperature with seasonal + diurnal variation.
    
    Seasonal: 5°C (winter) to 30°C (summer), sinusoidal
    Diurnal: ±5°C peak at 2 PM, trough at 5 AM
    """
    seasonal = 17.5 + 12.5 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    diurnal = 5.0 * np.sin(2 * np.pi * (hour - 5) / 24)
    noise = np.random.normal(0, 1.5)
    return round(seasonal + diurnal + noise, 1)


def generate_data() -> pd.DataFrame:
    """Generate the full synthetic dataset."""
    print(f"Generating {NUM_DAYS} days × {NUM_STATIONS} stations × {INTERVALS_PER_DAY} intervals/day...")
    
    start_date = datetime(2024, 1, 1)
    records = []

    for day in range(NUM_DAYS):
        current_date = start_date + timedelta(days=day)
        day_of_year = current_date.timetuple().tm_yday
        is_weekend = current_date.weekday() >= 5

        for interval in range(INTERVALS_PER_DAY):
            hour = interval * INTERVAL_MINUTES / 60.0
            timestamp = current_date + timedelta(minutes=interval * INTERVAL_MINUTES)
            temperature = generate_temperature(day_of_year, hour)

            # Select load profile
            if is_weekend:
                base_load_fraction = load_profile_weekend(hour)
            else:
                base_load_fraction = load_profile_weekday(hour)

            for station_idx in range(NUM_STATIONS):
                station_id = f"STN_{station_idx + 1:03d}"

                # Station-specific scaling (some stations busier than others)
                station_factor = 0.7 + 0.6 * (station_idx / (NUM_STATIONS - 1))

                # Temperature effect: higher temp → slightly more charging (AC usage)
                temp_factor = 1.0 + 0.003 * (temperature - 20)

                # Calculate power
                power = base_load_fraction * MAX_CHARGER_KW * station_factor * temp_factor

                # Add noise (±15%)
                noise = np.random.normal(1.0, 0.15)
                power = max(0, power * noise)

                # Occasional outage (~2% chance)
                if np.random.random() < 0.02:
                    power = 0.0

                power = round(min(power, MAX_CHARGER_KW), 2)

                records.append({
                    "timestamp": timestamp.isoformat(),
                    "station_id": station_id,
                    "power_kw": power,
                    "temperature_c": temperature,
                    "is_weekend": is_weekend,
                    "hour_of_day": int(hour),
                })

    df = pd.DataFrame(records)
    print(f"Generated {len(df):,} records")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Power stats: min={df['power_kw'].min():.2f}, max={df['power_kw'].max():.2f}, "
          f"mean={df['power_kw'].mean():.2f} kW")
    return df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = generate_data()
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved to {OUTPUT_FILE}")
    print(f"File size: {os.path.getsize(OUTPUT_FILE) / (1024*1024):.1f} MB")


if __name__ == "__main__":
    main()
