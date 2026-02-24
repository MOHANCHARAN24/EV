"""
Load Management Strategies

Implements two rule-based strategies:

1. Demand Response: When risk is HIGH/CRITICAL, recommend deferring non-priority
   charging sessions to reduce immediate load.

2. Load Shifting: When forecast identifies upcoming low-load windows, recommend
   moving flexible sessions to those windows.

Why rule-based:
- Fully explainable to operators and regulators
- Deterministic: same input → same recommendation
- No RL training instability or reward function design issues
- Easier to audit and validate

In production: Would add priority queues per customer tier, integration with
charger management systems, and configurable strategy weights.
"""
from typing import List, Dict, Any, Optional
from datetime import datetime


class DemandResponseStrategy:
    """Recommend load reduction when risk is HIGH or CRITICAL."""

    def __init__(self, deferral_pct: float = 0.30):
        """
        Args:
            deferral_pct: Fraction of load to recommend deferring (default 30%)
        """
        self.name = "DEMAND_RESPONSE"
        self.deferral_pct = deferral_pct

    def evaluate(self, risk_level: str, current_load_kw: float,
                 capacity_kw: float) -> Optional[Dict[str, Any]]:
        """Generate demand response recommendation if risk warrants it.
        
        Args:
            risk_level: Current risk classification
            current_load_kw: Current aggregate load
            capacity_kw: Maximum station capacity
            
        Returns:
            Recommendation dict or None if no action needed
        """
        if risk_level not in ("HIGH", "CRITICAL"):
            return None

        target_reduction = current_load_kw * self.deferral_pct
        target_load = current_load_kw - target_reduction

        if risk_level == "CRITICAL":
            urgency = "IMMEDIATE"
            action = (f"Defer {self.deferral_pct:.0%} of active sessions "
                     f"({target_reduction:.1f} kW reduction needed). "
                     f"Target load: {target_load:.1f} kW. "
                     f"Priority: Defer sessions with >50% charge first.")
        else:
            urgency = "RECOMMENDED"
            action = (f"Consider deferring non-priority sessions "
                     f"({target_reduction:.1f} kW potential reduction). "
                     f"New arrivals should be queued if at lower priority tier.")

        return {
            "strategy": self.name,
            "urgency": urgency,
            "action": action,
            "reason": f"Load at {current_load_kw:.1f} kW vs {capacity_kw:.0f} kW capacity ({risk_level} risk)",
            "target_reduction_kw": round(target_reduction, 2),
            "target_load_kw": round(target_load, 2),
            "timestamp": datetime.utcnow().isoformat(),
        }


class LoadShiftingStrategy:
    """Recommend shifting flexible loads to forecast low-load windows."""

    def __init__(self, low_load_threshold_pct: float = 0.40):
        """
        Args:
            low_load_threshold_pct: % of capacity below which a window is 'low-load'
        """
        self.name = "LOAD_SHIFTING"
        self.low_load_threshold_pct = low_load_threshold_pct

    def evaluate(self, risk_level: str, forecast_predictions: List[float],
                 forecast_timestamps: List[str],
                 capacity_kw: float) -> Optional[Dict[str, Any]]:
        """Identify the best window to shift load to.
        
        Args:
            risk_level: Current risk level
            forecast_predictions: Predicted load values
            forecast_timestamps: Corresponding timestamps
            capacity_kw: Maximum capacity
        
        Returns:
            Recommendation dict or None if no beneficial shift found
        """
        if risk_level == "LOW" or not forecast_predictions:
            return None

        # Find the lowest-load window in the forecast
        threshold = capacity_kw * self.low_load_threshold_pct
        
        low_windows = []
        for i, (pred, ts) in enumerate(zip(forecast_predictions, forecast_timestamps)):
            if pred < threshold:
                low_windows.append({"index": i, "load_kw": pred, "timestamp": ts})
        
        if not low_windows:
            return {
                "strategy": self.name,
                "urgency": "INFO",
                "action": "No low-load windows identified in forecast. Monitor for changes.",
                "reason": "All forecast windows above low-load threshold",
                "timestamp": datetime.utcnow().isoformat(),
            }

        # Find the best consecutive block of low-load windows
        best_start = low_windows[0]
        best_end = low_windows[0]
        best_avg = low_windows[0]["load_kw"]
        
        # Simple: pick the window with lowest average load
        if len(low_windows) >= 4:  # At least 1 hour of low load
            # Find 4-step (1 hour) window with lowest average
            min_avg = float("inf")
            for i in range(len(low_windows) - 3):
                window = low_windows[i:i+4]
                avg = sum(w["load_kw"] for w in window) / 4
                if avg < min_avg:
                    min_avg = avg
                    best_start = window[0]
                    best_end = window[-1]
                    best_avg = avg

        available_capacity = capacity_kw - best_avg
        
        return {
            "strategy": self.name,
            "urgency": "RECOMMENDED",
            "action": (f"Shift {available_capacity:.0f} kW of flexible load to window "
                      f"{best_start['timestamp']} — {best_end['timestamp']}. "
                      f"Forecast load in window: {best_avg:.1f} kW "
                      f"({best_avg/capacity_kw:.0%} utilization). "
                      f"Available headroom: {available_capacity:.0f} kW."),
            "reason": f"Forecast shows low-load window with {best_avg/capacity_kw:.0%} utilization",
            "optimal_window_start": best_start["timestamp"],
            "optimal_window_end": best_end["timestamp"],
            "window_avg_load_kw": round(best_avg, 2),
            "available_capacity_kw": round(available_capacity, 2),
            "timestamp": datetime.utcnow().isoformat(),
        }
