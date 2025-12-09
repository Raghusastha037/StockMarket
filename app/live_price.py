# ==============================
# ✅ PATH FIX
# ==============================
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ==============================
# ✅ IMPORTS
# ==============================
import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
import plotly.graph_objects as go

from src.data.live_api import get_live_intraday
from src.features.indicators import add_technical_indicators

# ==============================
# ✅ PAGE CONFIG
# ==============================
st.set_page_config(page_title="Live Stock Prediction", layout="wide")
st.title("🔮 LIVE Stock Price Prediction")

# ==============================
# ✅ LIVE DATE & TIME
# ==============================
now = datetime.now()
st.markdown(f"""
🕒 **Live Time:** `{now.strftime('%H:%M:%S')}`  
📅 **Date:** `{now.strftime('%d %B %Y')}`
""")
st.markdown("---")

# ==============================
# ✅ USER INPUTS
# ==============================
symbol = st.text_input("📌 Enter Stock Symbol", "AAPL")

interval = st.selectbox(
    "⏱️ Select Interval",
    ["1min", "5min", "15min", "30min", "60min"]
)

run_btn = st.button("🚀 Get Today's Prediction")

st.markdown("---")

# ==============================
# ✅ LOAD MODEL + FEATURES
# ==============================
@st.cache_resource
def load_model():
    artifact = joblib.load("models/xgb_model.joblib")
    model = artifact["model"]
    feature_names = artifact["features"]   # REQUIRED
    return model, feature_names

model, trained_features = load_model()

# ==============================
# ✅ MAIN PIPELINE
# ==============================
if run_btn:

    with st.spinner("📡 Fetching live market data..."):
        df = get_live_intraday(symbol, interval)

    if df is None or df.empty:
        st.error("❌ Invalid symbol or no API data available.")
        st.stop()

    # STANDARDIZE COLUMN NAMES
    df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    }, inplace=True)

    # ENFORCE NUMERIC
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(inplace=True)

    # ADD TECHNICAL INDICATORS
    df_ind = add_technical_indicators(df.copy())

    # ==============================
    # ⏰ FIX: ENSURE DATETIME INDEX
    # ==============================
    if "Datetime" in df_ind.columns:
        df_ind["Datetime"] = pd.to_datetime(df_ind["Datetime"])
        df_ind.set_index("Datetime", inplace=True)
    else:
        df_ind.index = pd.to_datetime(df_ind.index)

    # ==============================
    # 🎯 FEATURE ALIGNMENT (CRITICAL)
    # ==============================
    try:
        X_live = df_ind[trained_features].iloc[-1:]
    except Exception as e:
        st.error(f"❌ Feature mismatch: {e}")
        st.write("Live DF Columns:", df_ind.columns.tolist())
        st.write("Expected Features:", trained_features)
        st.stop()

    # ==============================
    # 💰 FIXED PREDICTION (RETURN → PRICE)
    # ==============================
    pred_return = float(model.predict(X_live)[0])
    last_price = float(df_ind["close"].iloc[-1])
    predicted_price = last_price * (1 + pred_return)

    st.success(
        f"💹 **Predicted Next Price:** ${predicted_price:.2f}  "
        f"(Return: {pred_return*100:.3f}%)"
    )

    st.markdown("---")

    # ==============================
    # 📈 ADVANCED LIVE CHART
    # ==============================
    st.subheader("📊 Live Market Chart (Candlestick + SMA + Volume + RSI)")

    time_col = df_ind.index

    fig = go.Figure()

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=time_col,
        open=df_ind["open"],
        high=df_ind["high"],
        low=df_ind["low"],
        close=df_ind["close"],
        name="Price"
    ))

    # SMA20
    if "ma_20" in df_ind.columns:
        fig.add_trace(go.Scatter(
            x=time_col,
            y=df_ind["ma_20"],
            mode="lines",
            name="MA 20"
        ))

    # Volume
    fig.add_trace(go.Bar(
        x=time_col,
        y=df_ind["volume"],
        name="Volume",
        yaxis="y2",
        opacity=0.3
    ))

    # RSI
    if "rsi_14" in df_ind.columns:
        fig.add_trace(go.Scatter(
            x=time_col,
            y=df_ind["rsi_14"],
            mode="lines",
            name="RSI 14",
            yaxis="y3"
        ))

    # Layout
    fig.update_layout(
        title=f"{symbol} Live Market Data",
        xaxis=dict(type="date", title="Time"),
        yaxis=dict(title="Price"),
        yaxis2=dict(title="Volume", overlaying="y", side="right"),
        yaxis3=dict(title="RSI", overlaying="y", side="right", anchor="free", position=0.95),
        height=800,
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Raw data view
    with st.expander("📄 View Raw Data"):
        st.dataframe(df_ind.tail(50))
