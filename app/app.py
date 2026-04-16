import streamlit as st
import pandas as pd
import numpy as np
import torch
import pickle
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.metrics import mean_squared_error, mean_absolute_error
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import DeepGRU
from src.config import MODEL_SAVE_PATH, SCALER_PATH, SEQ_LEN

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚡ Power Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Base & Font ── */
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* ── Background ── */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #21262d;
    }
    section[data-testid="stSidebar"] * {
        color: #c9d1d9 !important;
    }

    /* ── Header Banner ── */
    .app-header {
        background: linear-gradient(135deg, #0f2027 0%, #1a1f2e 50%, #0d1117 100%);
        border: 1px solid #21262d;
        border-radius: 12px;
        padding: 32px 36px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    .app-header::before {
        content: '';
        position: absolute;
        top: -40px; right: -40px;
        width: 200px; height: 200px;
        background: radial-gradient(circle, rgba(251,191,36,0.08) 0%, transparent 70%);
        border-radius: 50%;
    }
    .app-header h1 {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 26px;
        font-weight: 600;
        color: #fbbf24;
        margin: 0 0 6px 0;
        letter-spacing: -0.5px;
    }
    .app-header p {
        font-size: 14px;
        color: #8b949e;
        margin: 0;
        font-weight: 300;
        letter-spacing: 0.3px;
    }
    .app-header .tag {
        display: inline-block;
        background: rgba(251,191,36,0.12);
        color: #fbbf24;
        border: 1px solid rgba(251,191,36,0.25);
        border-radius: 20px;
        font-size: 11px;
        font-family: 'IBM Plex Mono', monospace;
        padding: 3px 10px;
        margin-top: 12px;
        margin-right: 6px;
        letter-spacing: 0.5px;
    }

    /* ── Section Headers ── */
    .section-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 28px 0 16px 0;
    }
    .section-header .line {
        flex: 1;
        height: 1px;
        background: linear-gradient(to right, #21262d, transparent);
    }
    .section-header span {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #8b949e;
        white-space: nowrap;
    }

    /* ── Metric Cards ── */
    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 8px;
    }
    .metric-card {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 20px 22px;
        position: relative;
        overflow: hidden;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #30363d; }
    .metric-card::after {
        content: '';
        position: absolute;
        bottom: 0; left: 0; right: 0;
        height: 2px;
    }
    .metric-card.rmse::after  { background: linear-gradient(to right, #ef4444, #f97316); }
    .metric-card.mae::after   { background: linear-gradient(to right, #3b82f6, #6366f1); }
    .metric-card.mean-a::after { background: linear-gradient(to right, #10b981, #059669); }
    .metric-card.mean-p::after { background: linear-gradient(to right, #f59e0b, #d97706); }

    .metric-card .label {
        font-size: 10px;
        font-family: 'IBM Plex Mono', monospace;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #6e7681;
        margin-bottom: 8px;
    }
    .metric-card .value {
        font-size: 28px;
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 600;
        color: #e6edf3;
        line-height: 1;
    }
    .metric-card .unit {
        font-size: 12px;
        color: #6e7681;
        margin-top: 4px;
        font-weight: 300;
    }

    /* ── Model Info Box ── */
    .model-info-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
    }
    .info-card {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 16px 20px;
    }
    .info-card .info-label {
        font-size: 10px;
        font-family: 'IBM Plex Mono', monospace;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #6e7681;
        margin-bottom: 6px;
    }
    .info-card .info-value {
        font-size: 15px;
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 600;
        color: #c9d1d9;
    }

    /* ── Insight Box ── */
    .insight-box {
        background: #161b22;
        border: 1px solid #21262d;
        border-left: 3px solid #fbbf24;
        border-radius: 8px;
        padding: 16px 20px;
        margin-top: 6px;
    }
    .insight-box .insight-title {
        font-size: 10px;
        font-family: 'IBM Plex Mono', monospace;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #fbbf24;
        margin-bottom: 8px;
    }
    .insight-box .insight-text {
        font-size: 14px;
        color: #c9d1d9;
        line-height: 1.6;
        font-weight: 300;
    }
    .insight-box .insight-text strong {
        color: #e6edf3;
        font-weight: 600;
    }

    /* ── Graph Container ── */
    .graph-container {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 4px;
    }

    /* ── Slider Label ── */
    .slider-label {
        font-size: 12px;
        color: #8b949e;
        font-family: 'IBM Plex Mono', monospace;
        margin-bottom: 6px;
    }

    /* ── Hide default streamlit elements ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display:none;}
    div[data-testid="stToolbar"] {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Load Model & Scaler ────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = DeepGRU()
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location="cpu"))
    model.eval()
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_artifacts()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 20px 0;'>
        <div style='font-family: IBM Plex Mono, monospace; font-size: 13px;
                    font-weight: 600; color: #fbbf24; letter-spacing: 1px;'>
            ⚡ POWER PREDICTOR
        </div>
        <div style='font-size: 11px; color: #6e7681; margin-top: 4px;'>
            Deep GRU · v1.0
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Data Source**")
    use_sample = st.checkbox("Use built-in sample data", value=True)

    if not use_sample:
        uploaded = st.file_uploader(
            "Upload CSV",
            type="csv",
            help="Must contain 'Global_active_power' column"
        )
    else:
        uploaded = None

    st.markdown("---")
    st.markdown("**Visualization**")
    n_display = st.slider(
        "Time steps to display",
        min_value=100,
        max_value=1000,
        value=500,
        step=50,
        help="Number of prediction steps shown in the chart"
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size: 11px; color: #6e7681; line-height: 1.7;'>
        <b style='color: #8b949e;'>Dataset</b><br>UCI Household Power<br><br>
        <b style='color: #8b949e;'>Architecture</b><br>2-Layer GRU<br><br>
        <b style='color: #8b949e;'>Sequence Length</b><br>60 time steps<br><br>
        <b style='color: #8b949e;'>Best Val Loss</b><br>0.000345
    </div>
    """, unsafe_allow_html=True)


# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def get_sample_data():
    processed_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "processed", "cleaned.csv"
    )
    return pd.read_csv(processed_path, index_col="datetime",
                       parse_dates=True).iloc[-3000:]

if use_sample:
    df = get_sample_data()
    data_label = "Sample · Last 3,000 records"
elif uploaded is not None:
    df = pd.read_csv(uploaded, index_col=0, parse_dates=True)
    data_label = f"Uploaded · {uploaded.name}"
else:
    st.markdown("""
    <div style='background:#161b22; border:1px solid #21262d; border-radius:10px;
                padding:32px; text-align:center; margin-top:40px;'>
        <div style='font-size:32px; margin-bottom:12px;'>📂</div>
        <div style='color:#8b949e; font-size:14px;'>
            Upload a CSV file or enable <strong style='color:#c9d1d9;'>Use built-in sample data</strong>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ── Run Prediction ─────────────────────────────────────────────────────────────
values = df["Global_active_power"].values.reshape(-1, 1)
scaled = scaler.transform(values)

X_list, actual_scaled = [], []
for i in range(SEQ_LEN, len(scaled)):
    X_list.append(scaled[i - SEQ_LEN: i])
    actual_scaled.append(scaled[i])

X_tensor = torch.tensor(np.array(X_list), dtype=torch.float32)
actual_scaled_arr = np.array(actual_scaled)

with torch.no_grad():
    preds_scaled = model(X_tensor).numpy()

actual = scaler.inverse_transform(actual_scaled_arr)
preds  = scaler.inverse_transform(preds_scaled)

rmse = np.sqrt(mean_squared_error(actual, preds))
mae  = mean_absolute_error(actual, preds)
mean_actual = float(actual.mean())
mean_pred   = float(preds.mean())
mean_diff_pct = abs(mean_actual - mean_pred) / mean_actual * 100


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="app-header">
    <h1>⚡ Electricity Consumption Predictor</h1>
    <p>Deep Recurrent Neural Network for smart grid power demand forecasting</p>
    <div>
        <span class="tag">GRU · 2 LAYERS</span>
        <span class="tag">SEQ LEN: 60</span>
        <span class="tag">UCI DATASET</span>
        <span class="tag">{data_label.upper()}</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Model Info ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <span>Model Information</span>
    <div class="line"></div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="model-info-grid">
    <div class="info-card">
        <div class="info-label">Architecture</div>
        <div class="info-value">Deep GRU</div>
    </div>
    <div class="info-card">
        <div class="info-label">Hidden Size</div>
        <div class="info-value">64 units · 2 layers</div>
    </div>
    <div class="info-card">
        <div class="info-label">Target Feature</div>
        <div class="info-value">Global Active Power</div>
    </div>
    <div class="info-card">
        <div class="info-label">Predictions Made</div>
        <div class="info-value">{len(preds):,}</div>
    </div>
    <div class="info-card">
        <div class="info-label">Best Val Loss (MSE)</div>
        <div class="info-value">0.000345</div>
    </div>
    <div class="info-card">
        <div class="info-label">Normalisation</div>
        <div class="info-value">MinMaxScaler [0,1]</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Metrics ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <span>Evaluation Metrics</span>
    <div class="line"></div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="metrics-grid">
    <div class="metric-card rmse">
        <div class="label">RMSE</div>
        <div class="value">{rmse:.4f}</div>
        <div class="unit">Root Mean Squared Error · kW</div>
    </div>
    <div class="metric-card mae">
        <div class="label">MAE</div>
        <div class="value">{mae:.4f}</div>
        <div class="unit">Mean Absolute Error · kW</div>
    </div>
    <div class="metric-card mean-a">
        <div class="label">Mean Actual</div>
        <div class="value">{mean_actual:.3f}</div>
        <div class="unit">Average observed power · kW</div>
    </div>
    <div class="metric-card mean-p">
        <div class="label">Mean Predicted</div>
        <div class="value">{mean_pred:.3f}</div>
        <div class="unit">Average predicted power · kW</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Graph ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <span>Prediction Visualisation</span>
    <div class="line"></div>
</div>
""", unsafe_allow_html=True)

n_display = st.slider(
    "Time steps to display",
    min_value=100,
    max_value=1000,
    value=n_display,
    step=50,
    key="main_slider"
)

n = min(n_display, len(preds))
actual_plot = actual[-n:].flatten()
preds_plot  = preds[-n:].flatten()
x_axis      = np.arange(n)

fig, ax = plt.subplots(figsize=(14, 5))
fig.patch.set_facecolor("#161b22")
ax.set_facecolor("#0d1117")

ax.plot(x_axis, actual_plot,
        color="#3b82f6", linewidth=1.8, alpha=0.9,
        label="Actual", zorder=3)
ax.plot(x_axis, preds_plot,
        color="#f97316", linewidth=1.8, alpha=0.85,
        label="Predicted", linestyle="--", zorder=4)

ax.fill_between(x_axis, actual_plot, preds_plot,
                alpha=0.06, color="#ffffff")

ax.set_title("Global Active Power — Actual vs Predicted",
             fontsize=13, fontweight="bold", color="#c9d1d9",
             pad=14, loc="left")
ax.set_xlabel("Time Steps (minutes)", fontsize=10, color="#6e7681", labelpad=8)
ax.set_ylabel("Power (kW)", fontsize=10, color="#6e7681", labelpad=8)

ax.tick_params(colors="#6e7681", labelsize=9)
for spine in ax.spines.values():
    spine.set_edgecolor("#21262d")

ax.grid(True, color="#21262d", linewidth=0.8, linestyle="-", alpha=0.8)
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
ax.grid(True, which="minor", color="#1c2128", linewidth=0.4, alpha=0.5)

legend = ax.legend(
    frameon=True, facecolor="#161b22", edgecolor="#30363d",
    labelcolor="#c9d1d9", fontsize=10, loc="upper right"
)

fig.tight_layout(pad=1.5)
st.markdown('<div class="graph-container">', unsafe_allow_html=True)
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)
plt.close()


# ── Insights ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <span>Model Insights</span>
    <div class="line"></div>
</div>
""", unsafe_allow_html=True)

# Dynamic insight logic
if rmse < 0.05:
    performance_text = "<strong>excellent</strong> predictive accuracy"
    rmse_note = f"RMSE of {rmse:.4f} kW is well within acceptable bounds for residential power forecasting."
elif rmse < 0.15:
    performance_text = "<strong>good</strong> predictive accuracy"
    rmse_note = f"RMSE of {rmse:.4f} kW suggests the model captures most consumption patterns reliably."
else:
    performance_text = "<strong>moderate</strong> predictive accuracy"
    rmse_note = f"RMSE of {rmse:.4f} kW — consider reviewing spike regions or extending training."

if mean_diff_pct < 2.0:
    bias_note = f"The model shows <strong>minimal bias</strong> — mean prediction ({mean_pred:.3f} kW) is within {mean_diff_pct:.2f}% of the actual mean ({mean_actual:.3f} kW)."
elif mean_diff_pct < 5.0:
    bias_note = f"A slight systematic <strong>{'over' if mean_pred > mean_actual else 'under'}-prediction bias</strong> of {mean_diff_pct:.2f}% exists, which may be addressable with further fine-tuning."
else:
    bias_note = f"A noticeable <strong>{'over' if mean_pred > mean_actual else 'under'}-prediction bias</strong> of {mean_diff_pct:.2f}% is present — consider retraining or checking data distribution."

mae_note = f"MAE of {mae:.4f} kW means predictions deviate by an average of {mae:.4f} kW per step — {'strong signal-tracking capability' if mae < 0.08 else 'acceptable for smart grid applications'}."

st.markdown(f"""
<div class="insight-box">
    <div class="insight-title">📊 Performance Summary</div>
    <div class="insight-text">
        The Deep GRU model demonstrates {performance_text} on the selected data window.
        {rmse_note}<br><br>
        {bias_note}<br><br>
        {mae_note}
    </div>
</div>
""", unsafe_allow_html=True)