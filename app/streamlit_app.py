"""Interactive multi-model analytics dashboard built with Streamlit.

Compares Linear Regression, Decision Tree Regression, and SVR (RBF kernel)
side by side with interactive controls, live predictions, and evaluation charts.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DATA_PATH,
    FEATURES,
    LINEAR_MODEL_PATH,
    MODEL_SPECS,
    RESULTS_DIR,
    SVR_MODEL_PATH,
    TREE_MODEL_PATH,
)
from src.data import build_feature_row, load_and_prepare
from src.models import load_linear_model, load_model, predict_surge

st.set_page_config(
    page_title="Surge Pricing ML — 3-Model Studio",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-title {font-size: 2.4rem; font-weight: 800; margin-bottom: 0;}
        .subtitle {color: #64748b; font-size: 1.05rem; margin-top: 0;}
        .surge-badge {font-size: 3rem; font-weight: 900; text-align: center; padding: 0.9rem; border-radius: 14px; margin-bottom: 0.75rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_models() -> dict:
    loaded = {}
    if LINEAR_MODEL_PATH.exists():
        m, feats = load_linear_model(LINEAR_MODEL_PATH)
        loaded["linear"] = (MODEL_SPECS["linear"]["label"], m, feats)
    if TREE_MODEL_PATH.exists():
        m = load_model(TREE_MODEL_PATH)
        loaded["tree"] = (MODEL_SPECS["tree"]["label"], m, list(getattr(m, "feature_names_in_", FEATURES)))
    if SVR_MODEL_PATH.exists():
        m = load_model(SVR_MODEL_PATH)
        loaded["svr"] = (MODEL_SPECS["svr"]["label"], m, list(getattr(m, "feature_names_in_", FEATURES)))
    return loaded


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_and_prepare(DATA_PATH)


def surge_color(value: float) -> str:
    if value < 1.05:
        return "#059669"
    if value < 1.25:
        return "#d97706"
    return "#dc2626"


st.markdown('<p class="main-title">🚕 Surge Pricing Prediction — 3-Model Studio</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Live comparison of Decision Tree (★ Best), Support Vector Regression (RBF), and Linear Regression</p>',
    unsafe_allow_html=True,
)

models = get_models()
if not models:
    st.error("No trained models found in models/. Run `python scripts/train_all.py` first.")
    st.stop()

df = get_data()

st.sidebar.header("🎛️ Zone & Weather Inputs")
demand = st.sidebar.slider("Ride requests (demand)", 1, 100, 18)
supply = st.sidebar.slider("Available drivers (supply)", 5, 100, 10)
temp_c = st.sidebar.slider("Temperature (°C)", -5.0, 35.0, 13.0, 0.5)
rain = st.sidebar.toggle("Raining", value=True)
is_weekend = st.sidebar.toggle("Weekend (Sat / Sun)", value=False)

X = build_feature_row(demand, supply, temp_c, int(rain), int(is_weekend))
ratio = demand / supply

if ratio > 1.86 or ratio < 0.2 or supply < 5:
    st.sidebar.warning("Outside training ratio range [0.20, 1.86]. Treat predictions as extrapolations.")

left, right = st.columns([1.1, 1.3])
with left:
    st.markdown("### Live Multi-Model Predictions")
    cols = st.columns(len(models))
    for col, (key, (label, mdl, feats)) in zip(cols, models.items()):
        val = float(predict_surge(mdl, X[feats])[0])
        c = surge_color(val)
        col.markdown(
            f'<div class="surge-badge" style="background:{c}18;color:{c};border:2px solid {c};">'
            f'{val:.2f}×<div style="font-size:0.95rem;font-weight:700;">{label}</div></div>',
            unsafe_allow_html=True,
        )

with right:
    st.markdown("### Engineered Feature Vector")
    c1, c2, c3 = st.columns(3)
    c1.metric("Demand / Supply Ratio", f"{ratio:.2f}×")
    c2.metric("Weather", "Rain" if rain else "Clear")
    c3.metric("Day Type", "Weekend" if is_weekend else "Weekday")
    st.dataframe(X, use_container_width=True, hide_index=True)

st.divider()

scores_path = RESULTS_DIR / "model_scores.csv"
if scores_path.exists():
    st.markdown("## 📊 Holdout Model Comparison (Chronological 80/20 Split)")
    scores = pd.read_csv(scores_path, index_col=0)
    test_scores = scores[scores.index.str.endswith("| test")].copy()
    test_scores.index = [idx.split(" |")[0] for idx in test_scores.index]
    st.dataframe(
        test_scores[["MSE", "RMSE", "MAE", "R2", "MAPE_pct", "Acc5_pct", "SurgeDet_pct"]].round(4),
        use_container_width=True,
    )

    fig = go.Figure()
    colors = {"Mean baseline": "#94a3b8", "Linear Regression (clipped)": "#d97706", "Decision Tree": "#059669", "SVR": "#2563eb"}
    fig.add_bar(
        x=list(test_scores.index),
        y=test_scores["R2"].values,
        marker_color=[colors.get(i, "#2563eb") for i in test_scores.index],
        text=[f"{v:.4f}" for v in test_scores["R2"].values],
        textposition="outside",
    )
    fig.update_layout(title="Test-Set R² (Higher is Better)", yaxis_title="R²", yaxis_range=[0, 1.08], height=400)
    st.plotly_chart(fig, use_container_width=True)

st.caption("Flagship web UI: `python app/flask_app.py` · Models: Linear Regression, Decision Tree (★), SVR (RBF)")
