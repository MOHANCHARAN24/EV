"""
Peak Risk Detection Engine

Compares current load + forecasted load against station capacity thresholds:
- LOW:      load < 60% capacity
- MEDIUM:   60% ≤ load < 80% capacity  
- HIGH:     80% ≤ load < 95% capacity
- CRITICAL: load ≥ 95% capacity

The threshold-based approach is deliberate:
- Fully explainable to operations teams
- No ML/black-box risk scoring
- Easy to tune per-site via configuration

In production: Thresholds would be configurable per station and adjustable
seasonally. Would also factor in ramp rate (rate of load increase).
"""
from typing import Dict, Any
from datetime import datetime


class PeakDetector:
    """Rule-based peak risk classifier."""

    # Risk level thresholds (% of max capacity)
    THRESHOLDS = {
        "LOW": 0.60,
        "MEDIUM": 0.80,
        "HIGH": 0.95,
    }

    def __init__(self, max_capacity_kw: float = 500.0):
        """
        Args:
            max_capacity_kw: Maximum total station capacity in kW
                            (default: 10 chargers × 50 kW = 500 kW)
        """
        self.max_capacity_kw = max_capacity_kw

    def classify(self, current_load_kw: float, forecast_peak_kw: float = None) -> Dict[str, Any]:
        """Classify current risk level.
        
        Uses the higher of current load and forecast peak for classification.
        This is conservative: we alert on both current AND predicted risk.
        
        Args:
            current_load_kw: Current aggregate load in kW
            forecast_peak_kw: Peak forecasted load (optional)
            
        Returns:
            Dict with risk_level, utilization_pct, message, and details
        """
        # Use the max of current and forecast for conservative risk assessment
        effective_load = current_load_kw
        if forecast_peak_kw is not None:
            effective_load = max(current_load_kw, forecast_peak_kw)

        utilization = effective_load / self.max_capacity_kw if self.max_capacity_kw > 0 else 0

        if utilization >= self.THRESHOLDS["HIGH"]:
            risk_level = "CRITICAL"
            message = (f"CRITICAL: Load at {utilization:.0%} of capacity "
                      f"({effective_load:.1f}/{self.max_capacity_kw:.0f} kW). "
                      f"Immediate load reduction required.")
        elif utilization >= self.THRESHOLDS["MEDIUM"]:
            risk_level = "HIGH"
            message = (f"HIGH RISK: Load at {utilization:.0%} of capacity "
                      f"({effective_load:.1f}/{self.max_capacity_kw:.0f} kW). "
                      f"Recommend activating demand response.")
        elif utilization >= self.THRESHOLDS["LOW"]:
            risk_level = "MEDIUM"
            message = (f"MODERATE: Load at {utilization:.0%} of capacity "
                      f"({effective_load:.1f}/{self.max_capacity_kw:.0f} kW). "
                      f"Monitor for further increases.")
        else:
            risk_level = "LOW"
            message = (f"NORMAL: Load at {utilization:.0%} of capacity "
                      f"({effective_load:.1f}/{self.max_capacity_kw:.0f} kW). "
                      f"No action needed.")

        return {
            "risk_level": risk_level,
            "utilization_pct": round(utilization * 100, 1),
            "current_load_kw": round(current_load_kw, 2),
            "forecast_peak_kw": round(forecast_peak_kw, 2) if forecast_peak_kw else None,
            "effective_load_kw": round(effective_load, 2),
            "capacity_kw": self.max_capacity_kw,
            "message": message,
            "timestamp": datetime.utcnow().isoformat(),
        }
