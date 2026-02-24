# Limitations & Future Improvements

## Current Limitations

### Data
- Synthetic data only — no real-world validation
- 90-day window insufficient for annual seasonality
- No demand growth trend modeled
- Temperature model is simplified (no real weather integration)

### ML
- LSTM is CPU-only — slow for real-time retraining
- Single point forecast — no uncertainty quantification
- ARIMA seasonal period approximated (m=48 vs m=96)
- No online learning — models become stale over time

### System
- No authentication/authorization on APIs
- No horizontal scaling (single-node Docker Compose)
- SQLite-grade concurrent write performance on PostgreSQL without connection pooling
- No monitoring/alerting infrastructure (Prometheus, Grafana)
- No CI/CD pipeline

### Load Management
- Rule-based only — may miss complex optimization opportunities
- No integration with actual charger control systems
- Strategies not validated against real utility tariffs

## Future Improvements

### Short-term (next iteration)
- [ ] Add JWT authentication to all APIs
- [ ] Implement connection pooling (pgBouncer)
- [ ] Add Prometheus metrics + Grafana dashboards
- [ ] Quantile regression for prediction intervals on LSTM
- [ ] Add GitHub Actions CI pipeline

### Medium-term
- [ ] Integrate real weather API (OpenWeatherMap)
- [ ] Implement Temporal Fusion Transformer
- [ ] Add OCPP integration for real charger data
- [ ] Deploy to AWS ECS with Terraform
- [ ] A/B test load management strategies

### Long-term
- [ ] Multi-site support with federated learning
- [ ] Integration with utility demand response programs
- [ ] Real-time pricing optimization
- [ ] Mobile operator app
