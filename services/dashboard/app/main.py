"""
EV Charging Load Forecasting — Operational Dashboard (Premium UI)

Streamlit dashboard with polished dark theme:
1. Hero KPI cards with gradient backgrounds
2. Load profile chart with smooth styling
3. Risk gauge with animated indicator
4. Recommendations with card-based layout
5. Model comparison with visual bars
6. Per-station heatmap-style breakdown

Auto-refreshes every 10 seconds.
"""
import os
import sys
import time
from datetime import datetime, timedelta

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import httpx
import pandas as pd

# Service URLs
INGESTION_URL = os.getenv("INGESTION_SERVICE_URL", "http://localhost:8000")
FORECAST_URL = os.getenv("FORECAST_SERVICE_URL", "http://localhost:8001")
LOAD_MANAGER_URL = os.getenv("LOAD_MANAGER_SERVICE_URL", "http://localhost:8002")

# Page config
st.set_page_config(
    page_title="EV Charging Load Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Premium Dark Theme CSS ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .main { padding: 0.5rem 1.5rem; }
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding-top: 1rem; max-width: 1400px; }

    /* Header bar */
    .header-bar {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 20px;
        border: 1px solid rgba(255,255,255,0.06);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .header-bar h1 {
        margin: 0; font-size: 1.7em; font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .header-bar .subtitle {
        color: rgba(255,255,255,0.5); font-size: 0.85em; margin-top: 4px;
    }
    .header-bar .live-dot {
        display: inline-block; width: 8px; height: 8px;
        background: #2ecc71; border-radius: 50%; margin-right: 6px;
        animation: blink 1.5s infinite;
    }
    @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }

    /* KPI Cards */
    .kpi-card {
        border-radius: 14px; padding: 20px 24px;
        border: 1px solid rgba(255,255,255,0.06);
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        position: relative; overflow: hidden;
    }
    .kpi-card::before {
        content: ''; position: absolute; top: 0; left: 0;
        width: 100%; height: 3px;
    }
    .kpi-card.blue { background: linear-gradient(145deg, #0a1628, #0d2137); }
    .kpi-card.blue::before { background: linear-gradient(90deg, #3498db, #2980b9); }
    .kpi-card.green { background: linear-gradient(145deg, #0a1a0f, #0d2214); }
    .kpi-card.green::before { background: linear-gradient(90deg, #2ecc71, #27ae60); }
    .kpi-card.orange { background: linear-gradient(145deg, #1a150a, #22190d); }
    .kpi-card.orange::before { background: linear-gradient(90deg, #f39c12, #e67e22); }
    .kpi-card.red { background: linear-gradient(145deg, #1a0a0a, #220d0d); }
    .kpi-card.red::before { background: linear-gradient(90deg, #e74c3c, #c0392b); }
    .kpi-card.purple { background: linear-gradient(145deg, #140a1a, #1a0d22); }
    .kpi-card.purple::before { background: linear-gradient(90deg, #9b59b6, #8e44ad); }

    .kpi-label { color: rgba(255,255,255,0.5); font-size: 0.78em; font-weight: 500;
                 text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
    .kpi-value { color: #ffffff; font-size: 2em; font-weight: 700; line-height: 1.1; }
    .kpi-unit { color: rgba(255,255,255,0.4); font-size: 0.45em; font-weight: 400; margin-left: 4px; }
    .kpi-icon { font-size: 1.6em; position: absolute; top: 16px; right: 20px; opacity: 0.3; }

    /* Risk badge */
    .risk-badge {
        display: inline-block; padding: 6px 16px; border-radius: 20px;
        font-weight: 700; font-size: 0.9em; letter-spacing: 0.5px;
    }
    .risk-low { background: rgba(46,204,113,0.15); color: #2ecc71; border: 1px solid rgba(46,204,113,0.3); }
    .risk-medium { background: rgba(243,156,18,0.15); color: #f39c12; border: 1px solid rgba(243,156,18,0.3); }
    .risk-high { background: rgba(231,76,60,0.15); color: #e74c3c; border: 1px solid rgba(231,76,60,0.3); }
    .risk-critical { background: rgba(192,57,43,0.2); color: #e74c3c; border: 1px solid rgba(192,57,43,0.4);
                     animation: pulse-bg 1s infinite; }
    @keyframes pulse-bg { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }

    /* Section cards */
    .section-card {
        background: linear-gradient(145deg, #0f0f1a, #1a1a2e);
        border-radius: 14px; padding: 20px 24px;
        border: 1px solid rgba(255,255,255,0.06);
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
        margin-bottom: 12px;
    }
    .section-title {
        color: rgba(255,255,255,0.8); font-size: 1em; font-weight: 600;
        margin-bottom: 12px; letter-spacing: 0.3px;
    }

    /* Recommendation cards */
    .rec-item {
        background: rgba(255,255,255,0.03); border-radius: 10px;
        padding: 14px 18px; margin: 8px 0;
        border-left: 3px solid #3498db;
    }
    .rec-item.urgent { border-left-color: #e74c3c; }
    .rec-item.warn { border-left-color: #f39c12; }
    .rec-item .rec-strategy {
        color: rgba(255,255,255,0.7); font-size: 0.75em; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.5px;
    }
    .rec-item .rec-action { color: rgba(255,255,255,0.9); font-size: 0.9em; margin-top: 6px; }
    .rec-item .rec-reason { color: rgba(255,255,255,0.4); font-size: 0.78em; margin-top: 4px; }

    /* Model comparison bar */
    .model-bar-bg {
        background: rgba(255,255,255,0.06); border-radius: 6px;
        height: 28px; width: 100%; position: relative; overflow: hidden;
    }
    .model-bar-fill {
        height: 100%; border-radius: 6px; display: flex;
        align-items: center; padding-left: 10px;
        font-size: 0.78em; font-weight: 600; color: white;
        transition: width 0.6s ease;
    }

    /* Hide Streamlit default elements */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .stDeployButton { display: none; }
    div[data-testid="stMetric"] { background: transparent; }
</style>
""", unsafe_allow_html=True)


def api_get(url: str, params: dict = None, timeout: float = 8.0):
    """Safe API call with error handling."""
    try:
        resp = httpx.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


# ── Fetch all data ──
current_load = api_get(f"{INGESTION_URL}/current-load")
history = api_get(f"{INGESTION_URL}/history", params={"limit": 500, "aggregate": True})
forecast = api_get(f"{FORECAST_URL}/forecast", params={"model": "lstm", "horizon": 96})
risk = api_get(f"{LOAD_MANAGER_URL}/risk-assessment", timeout=20.0)
recs = api_get(f"{LOAD_MANAGER_URL}/recommendations", timeout=20.0)
model_metrics = api_get(f"{FORECAST_URL}/model-metrics")
explanation_data = api_get(f"{FORECAST_URL}/explain", timeout=20.0)

# Derived values
total_load = current_load.get("total_load_kw", 0) if current_load else 0
active_stations = current_load.get("num_active_stations", 0) if current_load else 0
risk_level = risk.get("risk_level", "N/A") if risk else "N/A"
utilization = risk.get("utilization_pct", 0) if risk else 0
capacity = risk.get("capacity_kw", 500) if risk else 500
forecast_peak = max(forecast.get("predictions", [0])) if forecast and forecast.get("predictions") else 0

# ── Header ──
now_str = datetime.utcnow().strftime("%H:%M:%S UTC  •  %b %d, %Y")
st.markdown(f"""
<div class="header-bar">
    <h1>⚡ EV Charging Load Forecasting & Management</h1>
    <div class="subtitle"><span class="live-dot"></span>LIVE  •  {now_str}  •  Auto-refresh 10s</div>
</div>
""", unsafe_allow_html=True)

# ── KPI Cards Row ──
c1, c2, c3, c4, c5 = st.columns(5)

risk_color_map = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red", "CRITICAL": "red"}
risk_card_color = risk_color_map.get(risk_level, "blue")

with c1:
    st.markdown(f"""
    <div class="kpi-card blue">
        <div class="kpi-icon">⚡</div>
        <div class="kpi-label">Total Load</div>
        <div class="kpi-value">{total_load:.0f}<span class="kpi-unit">kW</span></div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="kpi-card green">
        <div class="kpi-icon">🔌</div>
        <div class="kpi-label">Active Stations</div>
        <div class="kpi-value">{active_stations}<span class="kpi-unit">/ 10</span></div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="kpi-card {risk_card_color}">
        <div class="kpi-icon">🚨</div>
        <div class="kpi-label">Peak Risk</div>
        <div class="kpi-value"><span class="risk-badge risk-{risk_level.lower()}">{risk_level}</span></div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="kpi-card purple">
        <div class="kpi-icon">📊</div>
        <div class="kpi-label">Utilization</div>
        <div class="kpi-value">{utilization:.0f}<span class="kpi-unit">%</span></div>
    </div>""", unsafe_allow_html=True)

with c5:
    st.markdown(f"""
    <div class="kpi-card orange">
        <div class="kpi-icon">🔮</div>
        <div class="kpi-label">24h Peak Forecast</div>
        <div class="kpi-value">{forecast_peak:.0f}<span class="kpi-unit">kW</span></div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)

# ── Main Content: Chart + Right Panel ──
chart_col, panel_col = st.columns([5, 2])

with chart_col:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Load Profile — Historical + LSTM Forecast</div>', unsafe_allow_html=True)

    fig = go.Figure()

    # Historical data
    if history and history.get("data"):
        hist_df = pd.DataFrame(history["data"])
        if "timestamp" in hist_df.columns and "total_power_kw" in hist_df.columns:
            hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"])
            hist_df = hist_df.sort_values("timestamp")

            fig.add_trace(go.Scatter(
                x=hist_df["timestamp"], y=hist_df["total_power_kw"],
                mode="lines", name="Historical Load",
                line=dict(color="#00d2ff", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(0, 210, 255, 0.08)",
            ))

    # Forecast overlay
    if forecast and forecast.get("predictions"):
        pred = forecast["predictions"]
        ts = forecast.get("timestamps", [])
        lower = forecast.get("lower_bounds")
        upper = forecast.get("upper_bounds")
        
        if ts:
            fc_df = pd.DataFrame({"timestamp": pd.to_datetime(ts), "predicted_kw": pred})
            
            if lower and upper:
                # Add confidence interval (shaded region)
                x_concat = fc_df["timestamp"].tolist() + fc_df["timestamp"].tolist()[::-1]
                y_concat = upper + lower[::-1]
                fig.add_trace(go.Scatter(
                    x=x_concat,
                    y=y_concat,
                    fill='toself',
                    fillcolor='rgba(255, 107, 107, 0.15)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name="95% Confidence Interval",
                    showlegend=True,
                    hoverinfo="skip"
                ))
            
            fig.add_trace(go.Scatter(
                x=fc_df["timestamp"], y=fc_df["predicted_kw"],
                mode="lines", name="LSTM Forecast",
                line=dict(color="#ff6b6b", width=2.5, dash="dot"),
                fill="tozeroy",
                fillcolor="rgba(255, 107, 107, 0.05)",
            ))

    # Capacity lines
    fig.add_hline(y=capacity, line_dash="dash", line_color="#f39c12", line_width=1.5,
                  annotation_text=f"Max Capacity ({capacity:.0f} kW)",
                  annotation_position="top left",
                  annotation_font=dict(color="#f39c12", size=11))
    fig.add_hline(y=capacity * 0.80, line_dash="dot", line_color="rgba(230,126,34,0.5)",
                  line_width=1, annotation_text="80% Threshold",
                  annotation_position="bottom left",
                  annotation_font=dict(color="rgba(230,126,34,0.6)", size=10))

    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="", showgrid=True, gridcolor="rgba(255,255,255,0.04)",
                   zeroline=False, tickfont=dict(color="rgba(255,255,255,0.4)", size=10)),
        yaxis=dict(title="Power (kW)", showgrid=True, gridcolor="rgba(255,255,255,0.04)",
                   zeroline=False, title_font=dict(color="rgba(255,255,255,0.5)", size=11),
                   tickfont=dict(color="rgba(255,255,255,0.4)", size=10)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(color="rgba(255,255,255,0.6)", size=11)),
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="rgba(15,15,26,0.95)", bordercolor="rgba(255,255,255,0.1)"),
    )

    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # SHAP Explainability Section
    st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔍 Explainable AI (SHAP) — Forecast Drivers</div>', unsafe_allow_html=True)
    
    if explanation_data and "feature_importance" in explanation_data:
        feat_imp = explanation_data["feature_importance"]
        
        labels = list(feat_imp.keys())
        values = list(feat_imp.values())
        
        friendly_names = {
            "historical_load": "Recent Load (kW)",
            "time_of_day": "Time of Day",
            "day_type": "Day of Week",
            "temperature": "Temperature (°C)"
        }
        labels = [friendly_names.get(l, l.replace("_", " ").title()) for l in labels]
        
        shap_fig = go.Figure(data=[go.Pie(
            labels=labels, 
            values=values, 
            hole=.6,
            marker_colors=["#3498db", "#9b59b6", "#f1c40f", "#e74c3c"],
            textinfo='label+percent',
            textposition='outside',
            textfont=dict(color='rgba(255,255,255,0.8)', size=11),
            hoverinfo='label+percent'
        )])
        shap_fig.update_layout(
            height=200, 
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            annotations=[dict(text='SHAP', x=0.5, y=0.5, font_size=16, showarrow=False, font_color='white')]
        )
        st.plotly_chart(shap_fig, use_container_width=True)
        st.markdown("<p style='font-size: 0.8em; color: rgba(255,255,255,0.4); text-align: center; margin-top: -10px;'>SHAP values indicate how much each feature contributes to the LSTM's current forecast vs the baseline.</p>", unsafe_allow_html=True)
    else:
        st.info("Loading Explainable AI data...")
        
    st.markdown('</div>', unsafe_allow_html=True)

# ── Right Panel: Gauge + Recommendations ──
with panel_col:
    # Risk Gauge
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🎯 Capacity Utilization</div>', unsafe_allow_html=True)

    if risk:
        colors_map = {"LOW": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c", "CRITICAL": "#c0392b"}
        bar_color = colors_map.get(risk_level, "#3498db")

        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=utilization,
            number={"suffix": "%", "font": {"size": 36, "color": "white"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "rgba(255,255,255,0.2)",
                         "tickfont": {"color": "rgba(255,255,255,0.3)", "size": 10}},
                "bar": {"color": bar_color, "thickness": 0.7},
                "bgcolor": "rgba(255,255,255,0.03)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60], "color": "rgba(46,204,113,0.08)"},
                    {"range": [60, 80], "color": "rgba(243,156,18,0.08)"},
                    {"range": [80, 95], "color": "rgba(231,76,60,0.08)"},
                    {"range": [95, 100], "color": "rgba(192,57,43,0.12)"},
                ],
                "threshold": {
                    "line": {"color": "#ffffff", "width": 2},
                    "thickness": 0.8, "value": utilization,
                },
            },
        ))
        gauge_fig.update_layout(
            height=180, margin=dict(l=20, r=20, t=20, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

        risk_msg = risk.get("message", "")
        if risk_level == "CRITICAL":
            st.markdown(f'<div style="background:rgba(192,57,43,0.15); padding:10px 14px; border-radius:8px; '
                        f'border-left:3px solid #c0392b; color:#e74c3c; font-size:0.85em;">{risk_msg}</div>',
                        unsafe_allow_html=True)
        elif risk_level == "HIGH":
            st.markdown(f'<div style="background:rgba(231,76,60,0.1); padding:10px 14px; border-radius:8px; '
                        f'border-left:3px solid #e74c3c; color:#e74c3c; font-size:0.85em;">{risk_msg}</div>',
                        unsafe_allow_html=True)
        elif risk_level == "MEDIUM":
            st.markdown(f'<div style="background:rgba(243,156,18,0.1); padding:10px 14px; border-radius:8px; '
                        f'border-left:3px solid #f39c12; color:#f39c12; font-size:0.85em;">{risk_msg}</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div style="background:rgba(46,204,113,0.08); padding:10px 14px; border-radius:8px; '
                        f'border-left:3px solid #2ecc71; color:#2ecc71; font-size:0.85em;">{risk_msg}</div>',
                        unsafe_allow_html=True)
    else:
        st.warning("⚠ Load Manager unavailable")

    st.markdown('</div>', unsafe_allow_html=True)

    # Recommendations
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📋 Recommendations</div>', unsafe_allow_html=True)

    if recs and recs.get("recommendations"):
        for rec in recs["recommendations"]:
            urgency = rec.get("urgency", "INFO")
            css_class = "urgent" if urgency == "IMMEDIATE" else ("warn" if urgency == "RECOMMENDED" else "")
            st.markdown(f"""
            <div class="rec-item {css_class}">
                <div class="rec-strategy">{rec.get('strategy', '')} • {urgency}</div>
                <div class="rec-action">{rec.get('action', '')}</div>
                <div class="rec-reason">{rec.get('reason', '')}</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="rec-item" style="border-left-color: #2ecc71;">
            <div class="rec-strategy">ALL CLEAR</div>
            <div class="rec-action">✅ System operating within normal parameters. No action required.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ── Model Performance ──
st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📈 Model Performance Comparison — 24h Forecast Horizon</div>', unsafe_allow_html=True)

if model_metrics and "baseline" in model_metrics:
    model_cols = st.columns(3)
    models_info = [
        ("baseline", "Baseline", "Persistence — repeats last value", "#95a5a6", "🔄"),
        ("arima", "ARIMA", "Statistical — captures linear trends", "#3498db", "📐"),
        ("lstm", "LSTM", "Deep Learning — primary model", "#2ecc71", "🧠"),
    ]

    baseline_rmse = model_metrics.get("baseline", {}).get("rmse", 1)

    for col, (key, name, desc, color, icon) in zip(model_cols, models_info):
        m = model_metrics.get(key, {})
        rmse = m.get("rmse", 0)
        mae = m.get("mae", 0)
        train_t = m.get("training_time_s", 0)

        # Bar width as percentage of baseline (inverted: lower = better)
        bar_pct = min((rmse / baseline_rmse) * 100, 100) if baseline_rmse > 0 else 100
        improvement = ((baseline_rmse - rmse) / baseline_rmse * 100) if baseline_rmse > 0 and key != "baseline" else 0

        with col:
            imp_text = f"<span style='color:{color}; font-size:0.85em;'>▲ {improvement:.0f}% better</span>" if improvement > 0 else ""
            st.markdown(f"""
            <div style="margin-bottom: 16px;">
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:6px;">
                    <span style="font-size:1.3em;">{icon}</span>
                    <span style="color:white; font-weight:600; font-size:1.05em;">{name}</span>
                </div>
                <div style="color:rgba(255,255,255,0.4); font-size:0.78em; margin-bottom:10px;">{desc}</div>
                <div style="color:rgba(255,255,255,0.5); font-size:0.78em; margin-bottom:4px;">RMSE</div>
                <div class="model-bar-bg">
                    <div class="model-bar-fill" style="width:{bar_pct}%; background: linear-gradient(90deg, {color}, {color}88);">
                        {rmse:.1f} kW
                    </div>
                </div>
                <div style="display:flex; justify-content:space-between; margin-top:8px; font-size:0.8em;">
                    <span style="color:rgba(255,255,255,0.4);">MAE: {mae:.1f} kW</span>
                    <span style="color:rgba(255,255,255,0.4);">⏱ {train_t:.1f}s</span>
                </div>
                <div style="margin-top:4px;">{imp_text}</div>
            </div>""", unsafe_allow_html=True)

    best = model_metrics.get("best_model", "lstm").upper()
    st.markdown(f"""
    <div style="text-align:center; margin-top:8px; padding:10px;
                background:rgba(46,204,113,0.08); border-radius:10px;
                border:1px solid rgba(46,204,113,0.2);">
        <span style="color:#2ecc71; font-weight:600;">🏆 Best Model: {best}</span>
        <span style="color:rgba(255,255,255,0.4); font-size:0.85em;"> — Selected for production forecasting</span>
    </div>""", unsafe_allow_html=True)
else:
    st.info("Model metrics not available. Run `python scripts/train_models.py` first.")

st.markdown('</div>', unsafe_allow_html=True)

# ── Per-Station Load ──
if current_load and current_load.get("per_station"):
    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔌 Per-Station Load Distribution</div>', unsafe_allow_html=True)

    stations = current_load["per_station"]
    station_df = pd.DataFrame([
        {"Station": k, "Power (kW)": v} for k, v in stations.items()
    ]).sort_values("Station")

    bar_fig = go.Figure()
    max_val = station_df["Power (kW)"].max() if len(station_df) > 0 else 10
    colors = []
    for v in station_df["Power (kW)"]:
        if v == 0:
            colors.append("rgba(255,255,255,0.1)")
        elif v < max_val * 0.4:
            colors.append("#2ecc71")
        elif v < max_val * 0.7:
            colors.append("#f39c12")
        else:
            colors.append("#e74c3c")

    bar_fig.add_trace(go.Bar(
        x=station_df["Station"], y=station_df["Power (kW)"],
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}" for v in station_df["Power (kW)"]],
        textposition="outside",
        textfont=dict(color="rgba(255,255,255,0.6)", size=11),
        width=0.6,
    ))

    bar_fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(showgrid=False, tickfont=dict(color="rgba(255,255,255,0.5)", size=10)),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)",
                   tickfont=dict(color="rgba(255,255,255,0.3)", size=10),
                   title="Power (kW)", title_font=dict(color="rgba(255,255,255,0.3)", size=10),
                   range=[0, max_val * 1.3]),
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        bargap=0.25,
    )
    st.plotly_chart(bar_fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ── Auto-refresh ──
time.sleep(10)
st.rerun()
