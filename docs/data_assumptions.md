# Data Assumptions

## Dataset

**Type**: Synthetic, generated via `scripts/generate_data.py`

**Parameters**:
- 90 days (Jan 1 – Mar 31, 2024)
- 10 charging stations (STN_001 to STN_010)
- 15-minute intervals (96 intervals/day)
- ~86,400 total records

## Load Profiles

### Weekday Pattern
Based on published EV charging studies (INL, EPRI):
- **Morning peak** (7–9 AM): Commuter arrival, 65–80% of charger capacity
- **Midday plateau** (10 AM – 4 PM): Moderate at 45–50%
- **Evening peak** (5–8 PM): Return home, 70–85%
- **Overnight** (10 PM – 5 AM): Low base load, 6–10%

### Weekend Pattern
- No commute spikes
- Broader midday utilization (10 AM – 4 PM at 45–55%)
- Gradual ramp up/down

## Station Heterogeneity

Stations have different base utilization (factor 0.7–1.3) to simulate:
- Some stations in busier locations (commercial, highway)
- Some in quieter areas (residential)

## Environmental Factors

- **Temperature**: Seasonal sinusoidal (5°C winter to 30°C summer) + diurnal ±5°C
- Temperature increases load slightly (+0.3% per degree above 20°C) due to AC/heating impact

## Noise & Anomalies

- ±15% Gaussian noise on every reading
- 2% random outage probability per interval per station (power = 0)
- Seed = 42 for reproducibility

## Limitations

- No inter-day demand growth trend
- No holiday effects
- No weather events (storms, extreme heat)
- Simplified temperature model
- In production, would use real utility AMI data and weather APIs
