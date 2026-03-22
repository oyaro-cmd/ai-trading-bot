import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import joblib
import yaml
from src.risk_manager import RiskManager


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def predict_latest(config):
    df       = pd.read_csv(config['data']['processed_path'], index_col=0, parse_dates=True)
    features = config['model']['features']
    xgb      = joblib.load(config['model']['xgb_path'])
    rm       = RiskManager(config)

    latest     = df[features].iloc[-1:]
    proba      = xgb.predict_proba(latest)[0]
    direction  = int(xgb.predict(latest)[0])
    confidence = float(max(proba))

    entry  = float(df['Close'].iloc[-1])
    atr    = float(df['atr'].iloc[-1])
    signal = "BUY" if direction == 1 else "SELL"

    if not rm.should_trade(confidence):
        signal = "HOLD"

    sl   = rm.stop_loss(entry, atr, 1 if direction == 1 else -1)
    tp   = rm.take_profit(entry, atr, 1 if direction == 1 else -1)
    size = rm.position_size(entry, sl)

    print(f"\n{'='*45}")
    print(f"  📍 Signal     : {signal}")
    print(f"  🎯 Confidence : {confidence:.2%}")
    print(f"  💰 Entry      : ${entry:,.2f}")
    print(f"  🛑 Stop Loss  : ${sl:,.2f}")
    print(f"  ✅ Take Profit: ${tp:,.2f}")
    print(f"  📦 Size       : {size:.6f} BTC")
    print(f"{'='*45}\n")

    return {
        "signal":     signal,
        "confidence": confidence,
        "entry":      entry,
        "sl":         sl,
        "tp":         tp,
        "size":       size
    }


if __name__ == "__main__":
    from src.telegram_alerts import send_signal_alert

    config = load_config()
    result = predict_latest(config)

    if result['signal'] != "HOLD":
        send_signal_alert(
            signal     = result['signal'],
            confidence = result['confidence'],
            entry      = result['entry'],
            sl         = result['sl'],
            tp         = result['tp'],
            size       = result['size']
        )
    else:
        print("🟡 HOLD — no alert sent (confidence too low)")
