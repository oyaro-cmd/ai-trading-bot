import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ccxt
import pandas as pd
import yaml
import time
from datetime import datetime


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def fetch_data(config):
    cfg = config['data']
    symbol    = "BTC/USDT"
    timeframe = cfg['interval']
    print(f"📥 Fetching {symbol} {timeframe} data via Binance (ccxt)...")

    exchange = ccxt.binance({'enableRateLimit': True})
    since    = exchange.parse8601(cfg['start'] + "T00:00:00Z")

    all_ohlcv = []
    while True:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        last_ts = ohlcv[-1][0]
        since   = last_ts + 1
        print(f"  → Fetched up to {datetime.utcfromtimestamp(last_ts/1000).strftime('%Y-%m-%d %H:%M')} | Total: {len(all_ohlcv)} rows")
        if len(ohlcv) < 1000:
            break
        time.sleep(exchange.rateLimit / 1000)

    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df.index.name = 'Date'
    df.dropna(inplace=True)

    os.makedirs(os.path.dirname(cfg['raw_path']), exist_ok=True)
    df.to_csv(cfg['raw_path'])
    print(f"✅ Saved {len(df)} rows → {cfg['raw_path']}")
    return df


def load_raw(config):
    return pd.read_csv(config['data']['raw_path'], index_col=0, parse_dates=True)


if __name__ == "__main__":
    config = load_config()
    fetch_data(config)
