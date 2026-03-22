import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import ta
import yaml


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df['Close']
    high  = df['High']
    low   = df['Low']
    vol   = df['Volume']

    # Momentum
    df['rsi'] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # Trend
    macd_obj          = ta.trend.MACD(close)
    df['macd']        = macd_obj.macd()
    df['macd_signal'] = macd_obj.macd_signal()
    df['ema_20']      = ta.trend.EMAIndicator(close, window=20).ema_indicator()
    df['ema_50']      = ta.trend.EMAIndicator(close, window=50).ema_indicator()

    # Volatility
    bb             = ta.volatility.BollingerBands(close, window=20)
    df['bb_upper'] = bb.bollinger_hband()
    df['bb_lower'] = bb.bollinger_lband()
    df['atr']      = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    # Volume
    df['volume_sma'] = vol.rolling(window=20).mean()
    df['obv']        = ta.volume.OnBalanceVolumeIndicator(close, vol).on_balance_volume()

    # Price Action
    df['candle_body']  = (df['Close'] - df['Open']) / df['Open']
    df['high_low_pct'] = (df['High'] - df['Low']) / df['Low']
    bb_range           = (df['bb_upper'] - df['bb_lower']).replace(0, np.nan)
    df['close_vs_bb']  = (df['Close'] - df['bb_lower']) / bb_range

    # Regime
    df['trend']      = (df['ema_20'] > df['ema_50']).astype(int)
    df['rsi_regime'] = pd.cut(
        df['rsi'],
        bins=[0, 30, 50, 70, 100],
        labels=[0, 1, 2, 3]
    ).astype(float)

    # Target: price up >0.3% in next 3 candles
    forward_return = (df['Close'].shift(-3) - df['Close']) / df['Close']
    df['target']   = (forward_return > 0.003).astype(int)

    df.dropna(inplace=True)
    return df


def build_features(config):
    from src.data_loader import load_raw
    df  = load_raw(config)
    df  = add_features(df)
    out = config['data']['processed_path']
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out)
    print(f"✅ Feature set saved → {out} | Shape: {df.shape}")
    return df


if __name__ == "__main__":
    config = load_config()
    build_features(config)
