import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import ccxt
import joblib
import pandas as pd
import yaml
from src.features import add_features
from src.risk_manager import RiskManager
from src.telegram_alerts import send_signal_alert, send_startup_alert, send_error_alert


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def fetch_latest_candles():
    exchange = ccxt.binance({'enableRateLimit': True})
    ohlcv    = exchange.fetch_ohlcv('BTC/USDT', '1h', limit=500)
    df       = pd.DataFrame(ohlcv, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df.index.name = 'Date'
    df.dropna(inplace=True)
    return df


def main():
    config      = load_config()
    xgb         = joblib.load(config['model']['xgb_path'])
    rm          = RiskManager(config)
    features    = config['model']['features']
    last_signal = None   # deduplication tracker

    send_startup_alert()
    print("🤖 Bot running — checking every hour...")
    print("Press CTRL+C to stop.\n")

    while True:
        try:
            # Step 1 — Fetch latest 500 candles
            print("📥 Fetching latest candles from Binance...")
            df = fetch_latest_candles()
            print(f"✅ Fetched 500 candles | Latest close: ${df['Close'].iloc[-1]:,.2f}")

            # Step 2 — Build features
            df = add_features(df)
            df.to_csv(config['data']['processed_path'])

            # Step 3 — Predict
            latest     = df[features].iloc[-1:]
            proba      = xgb.predict_proba(latest)[0]
            direction  = int(xgb.predict(latest)[0])
            confidence = float(max(proba))

            entry  = float(df['Close'].iloc[-1])
            atr    = float(df['atr'].iloc[-1])
            ema50  = float(df['ema_50'].iloc[-1])
            signal = "BUY" if direction == 1 else "SELL"

            # Step 4 — Confidence filter
            if not rm.should_trade(confidence):
                signal = "HOLD"

            # Step 5 — Trend confirmation filter (KEY FIX)
            # Only BUY above EMA50, only SELL below EMA50
            if signal == "BUY" and entry < ema50:
                print(f"🚫 BUY blocked — price ${entry:,.2f} below EMA50 ${ema50:,.2f}")
                signal = "HOLD"

            if signal == "SELL" and entry > ema50:
                print(f"🚫 SELL blocked — price ${entry:,.2f} above EMA50 ${ema50:,.2f}")
                signal = "HOLD"

            sl   = rm.stop_loss(entry, atr, 1 if direction == 1 else -1)
            tp   = rm.take_profit(entry, atr, 1 if direction == 1 else -1)
            size = rm.position_size(entry, sl)

            # Step 6 — Print signal
            print(f"\n{'='*45}")
            print(f"  📍 Signal     : {signal}")
            print(f"  🎯 Confidence : {confidence:.2%}")
            print(f"  💰 Entry      : ${entry:,.2f}")
            print(f"  📊 EMA50      : ${ema50:,.2f}")
            print(f"  🛑 Stop Loss  : ${sl:,.2f}")
            print(f"  ✅ Take Profit: ${tp:,.2f}")
            print(f"  📦 Size       : {size:.6f} BTC")
            print(f"{'='*45}\n")

            # Step 7 — Send Telegram (with deduplication)
            if signal != "HOLD" and signal != last_signal:
                send_signal_alert(
                    signal     = signal,
                    confidence = confidence,
                    entry      = entry,
                    sl         = sl,
                    tp         = tp,
                    size       = size
                )
                last_signal = signal

            elif signal == last_signal:
                print(f"⏭️ Same signal ({signal}) as last alert — skipping duplicate\n")

            else:
                print("🟡 HOLD — no alert sent, waiting for next candle...\n")

            print(f"⏰ Next check in 1 hour...\n")
            time.sleep(3600)

        except KeyboardInterrupt:
            print("\n🛑 Bot stopped by user.")
            break

        except Exception as e:
            print(f"⚠️ Error: {e}")
            send_error_alert(str(e))
            print("🔄 Retrying in 60 seconds...")
            time.sleep(60)


if __name__ == "__main__":
    main()
