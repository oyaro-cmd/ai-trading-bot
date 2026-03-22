import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib
import yaml

st.set_page_config(page_title="AI Trading Bot", layout="wide", page_icon="🤖")

@st.cache_data
def load_config():
    with open("config.yaml") as f:
        return yaml.safe_load(f)

@st.cache_data
def load_data(path):
    return pd.read_csv(path, index_col=0, parse_dates=True)

config   = load_config()
df       = load_data(config['data']['processed_path'])
xgb      = joblib.load(config['model']['xgb_path'])
features = config['model']['features']

latest     = df[features].iloc[-1:]
proba      = xgb.predict_proba(latest)[0]
pred       = int(xgb.predict(latest)[0])
confidence = float(max(proba))

if confidence < config['risk']['min_confidence']:
    signal = "🟡 HOLD"
elif pred == 1:
    signal = "🟢 BUY"
else:
    signal = "🔴 SELL"

# Header
st.title("🤖 AI Trading Bot — BTC/USDT")
st.caption(f"Model: XGBoost  |  Last bar: {df.index[-1]}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Signal",        signal)
c2.metric("Confidence",    f"{confidence:.2%}")
c3.metric("Current Price", f"${df['Close'].iloc[-1]:,.2f}")
c4.metric("RSI",           f"{df['rsi'].iloc[-1]:.1f}")

st.divider()

# Price + EMA chart
st.subheader("📈 Price + EMA 20/50")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index[-500:], y=df['Close'].iloc[-500:],
                          name="Close",  line=dict(color="#00b4d8", width=1.5)))
fig.add_trace(go.Scatter(x=df.index[-500:], y=df['ema_20'].iloc[-500:],
                          name="EMA 20", line=dict(color="#f77f00", dash="dot")))
fig.add_trace(go.Scatter(x=df.index[-500:], y=df['ema_50'].iloc[-500:],
                          name="EMA 50", line=dict(color="#d62828", dash="dot")))
fig.update_layout(height=420, template="plotly_dark", xaxis_rangeslider_visible=False)
st.plotly_chart(fig, use_container_width=True)

# RSI chart
st.subheader("📊 RSI (14)")
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=df.index[-500:], y=df['rsi'].iloc[-500:],
                           name="RSI", line=dict(color="#7209b7")))
fig2.add_hline(y=70, line_dash="dot", line_color="red",   annotation_text="Overbought")
fig2.add_hline(y=30, line_dash="dot", line_color="green", annotation_text="Oversold")
fig2.update_layout(height=260, template="plotly_dark")
st.plotly_chart(fig2, use_container_width=True)

# Equity curve
try:
    eq = pd.read_csv("data/equity_curve.csv", index_col=0, parse_dates=True)
    eq.columns = ["Equity ($)"]
    st.subheader("💰 Backtest Equity Curve")
    st.line_chart(eq)
except FileNotFoundError:
    st.info("▶ Run `python src/backtest.py` first to generate the equity curve.")

# Feature importance
try:
    st.subheader("🔍 Feature Importance")
    st.image("data/feature_importance.png")
except:
    pass
