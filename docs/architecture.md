# Architecture

## System Design

The platform follows a **service-oriented architecture** with 4 independent services connected via REST APIs and a shared PostgreSQL database.

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Simulator  │────▶│  Ingestion   │────▶│  PostgreSQL  │◀────│  Forecast    │
│  (CSV replay)│     │  (FastAPI)   │     │  (TimeSeries)│     │  (FastAPI)   │
└──────────────┘     └──────────────┘     └──────────────┘     └──────┬───────┘
                            │                                         │
                            ▼                                         ▼
                     ┌──────────────┐                          ┌──────────────┐
                     │   Dashboard  │◀─────────────────────────│ Load Manager │
                     │  (Streamlit) │                          │  (FastAPI)   │
                     └──────────────┘                          └──────────────┘
```

## Design Decisions

### Why FastAPI over Flask/Django?
- Async natively (critical for I/O-bound ingestion)
- Auto-generated OpenAPI docs
- Pydantic validation built-in
- Minimal overhead

### Why PostgreSQL over InfluxDB?
- At MVP scale (~86K records), PostgreSQL with BRIN indexes handles time-series efficiently
- Familiar tooling and ecosystem
- InfluxDB adds operational complexity without proportional benefit at this volume
- BRIN indexes provide near-O(1) time range scans on append-only data

### Why REST replay over Kafka?
- Simulated streaming at ~1 req/sec does not justify Kafka's operational overhead
- REST is simpler to debug and monitor
- In production with 10K+ chargers, Kafka would be warranted

### Why Streamlit over React?
- Zero frontend build tooling
- Python-native (same language as backend)
- Sufficient for operational dashboards
- React would be chosen if we needed complex interactivity

### Why Docker Compose over Kubernetes?
- MVP is single-node
- docker-compose provides dependency ordering and shared networking
- K8s would be adopted for multi-node production deployment

## Scalability Path

| Current (MVP) | Production Scale |
|---------------|-----------------|
| 10 chargers | 10K+ chargers |
| CSV replay | Kafka streams |
| PostgreSQL | TimescaleDB or InfluxDB |
| Single node | Kubernetes cluster |
| CPU inference | GPU inference |
| docker-compose | Helm charts |
