import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ccxt
import time
import yaml
import joblib
import pandas as pd
from src.features import add_features
from src.risk_manager import RiskManager

def load_config():
    with open("config.yaml") as f:
        return yaml.safe_load(f)

def fetch_latest(exchange, symbol="BTC/USDT", timeframe="1h", limit=200):
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    df    = pd.DataFrame(ohlcv, columns=['timestamp','Open','High','Low','Close','Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    return df

def run_live(api_key, api_secret, passphrase):
    config = load_config()
    xgb    = joblib.load(config['model']['xgb_path'])
    rm     = RiskManager(config)

    # Connect to OKX
    exchange = ccxt.okx({
        'apiKey':     c59cPYAqc8PVofD0ZweiJIPYNzflna4Z32jNbbwzlF4i1LLLh36jzygRhGgCBIMA,
        'secret':     5yCkfUCPn5liEyMOnq8NkZZH2iiKTdU5z4EuwScv6U6qfsI62fByxQ30jxyNdAFv,
       'enableRateLimit': True,
    })

    print("🤖 Live trader started — checking every hour...")

    while True:
        try:
            # Fetch + engineer features
            df       = fetch_latest(exchange)
            df       = add_features(df)
            features = config['model']['features']
            latest   = df[features].iloc[-1:]

            # Predict
            proba      = xgb.predict_proba(latest)[0]
            direction  = int(xgb.predict(latest)[0])
            confidence = float(max(proba))
            entry      = float(df['Close'].iloc[-1])
            atr        = float(df['atr'].iloc[-1])

            signal = "BUY" if direction == 1 else "SELL"
            if not rm.should_trade(confidence):
                signal = "HOLD"

            print(f"[{pd.Timestamp.now()}] Signal: {signal} | Confidence: {confidence:.2%} | Price: ${entry:,.2f}")

            # Get current open position
            positions  = exchange.fetch_positions(['BTC/USDT:USDT'])
            in_trade   = any(float(p['contracts']) > 0 for p in positions if p['symbol'] == 'BTC/USDT:USDT')

            sl   = rm.stop_loss(entry, atr, 1 if direction == 1 else -1)
            tp   = rm.take_profit(entry, atr, 1 if direction == 1 else -1)
            size = rm.position_size(entry, sl)

            # Execute BUY
            if signal == "BUY" and not in_trade:
                order = exchange.create_order(
                    symbol='BTC/USDT:USDT',
                    type='market',
                    side='buy',
                    amount=size,
                    params={'stopLoss': {'triggerPrice': sl},
                            'takeProfit': {'triggerPrice': tp}}
                )
                print(f"✅ BUY order placed: {order['id']} | Size: {size} BTC")

            # Execute SELL/close
            elif signal == "SELL" and in_trade:
                order = exchange.create_order(
                    symbol='BTC/USDT:USDT',
                    type='market',
                    side='sell',
                    amount=size,
                    params={'reduceOnly': True}
                )
                print(f"🔴 SELL order placed: {order['id']}")

            # Wait for next candle close (1 hour)
            time.sleep(3600)

        except Exception as e:
            print(f"⚠️ Error: {e}")
            time.sleep(60)   # retry after 1 minute on error

if __name__ == "__main__":
    # Get API keys from OKX → Account → API Management
    API_KEY    = "your_okx_api_key"
    API_SECRET = "your_okx_api_secret"
    PASSPHRASE = "your_okx_passphrase"

    run_live(API_KEY, API_SECRET, PASSPHRASE)
