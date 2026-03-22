import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
import yaml


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def run_backtest(config):
    df = pd.read_csv(config["data"]["processed_path"], index_col=0, parse_dates=True)
    df = df.sort_index()

    xgb = joblib.load(config["model"]["xgb_path"])
    features = config["model"]["features"]

    if "ema50" not in df.columns:
        df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()

    X = df[features]
    proba = xgb.predict_proba(X)

    df["pred"] = xgb.predict(X)
    df["conf"] = proba.max(axis=1)

    cfg = config["backtest"]
    init_cash = float(cfg["init_cash"])
    cash = init_cash
    fees = float(cfg["fees"])
    min_conf = float(config["risk"]["min_confidence"])

    equity = [cash]
    trades = []

    position_qty = 0.0
    entry_px = 0.0
    entry_value = 0.0
    highest_price = 0.0

    trailing_pct = 0.12     # wider than 8% to avoid overly early exits
    position_pct = 0.25     # use only 25% of available cash per trade
    cooldown_bars = 3       # wait 3 candles after each exit
    cooldown_left = 0

    low_conf_skips = 0
    trend_filtered = 0

    for i in range(len(df) - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]

        price = float(row["Close"])
        next_price = float(next_row["Close"])
        signal = int(row["pred"])
        conf = float(row["conf"])
        ema50 = float(row["ema50"])

        # Manage open position first
        if position_qty > 0:
            highest_price = max(highest_price, price)
            trailing_stop_price = highest_price * (1 - trailing_pct)

            if price <= trailing_stop_price:
                proceeds = position_qty * price * (1 - fees)
                pnl = proceeds - entry_value

                trades.append({
                    "entry": entry_px,
                    "exit": price,
                    "pnl": pnl,
                    "reason": "trailing_stop"
                })

                cash += proceeds
                position_qty = 0.0
                entry_px = 0.0
                entry_value = 0.0
                highest_price = 0.0
                cooldown_left = cooldown_bars

                equity.append(cash)
                continue

        # Confidence filter
        if conf < min_conf:
            low_conf_skips += 1
            current_equity = cash + position_qty * next_price
            equity.append(current_equity)

            if cooldown_left > 0 and position_qty == 0:
                cooldown_left -= 1
            continue

        # Trend filter for long entries
        trend_ok = price > ema50

        # Buy only when flat, out of cooldown, and trend is up
        if signal == 1 and position_qty == 0:
            if cooldown_left > 0:
                cooldown_left -= 1
            elif not trend_ok:
                trend_filtered += 1
            else:
                deploy_cash = cash * position_pct

                if deploy_cash > 0:
                    position_qty = (deploy_cash * (1 - fees)) / price
                    entry_px = price
                    entry_value = deploy_cash
                    highest_price = price
                    cash -= deploy_cash

        # Sell signal for open long
        elif signal == 0 and position_qty > 0:
            proceeds = position_qty * price * (1 - fees)
            pnl = proceeds - entry_value

            trades.append({
                "entry": entry_px,
                "exit": price,
                "pnl": pnl,
                "reason": "signal"
            })

            cash += proceeds
            position_qty = 0.0
            entry_px = 0.0
            entry_value = 0.0
            highest_price = 0.0
            cooldown_left = cooldown_bars

        elif cooldown_left > 0 and position_qty == 0:
            cooldown_left -= 1

        current_equity = cash + position_qty * next_price
        equity.append(current_equity)

    # Final liquidation
    if position_qty > 0:
        final_price = float(df["Close"].iloc[-1])
        proceeds = position_qty * final_price * (1 - fees)
        pnl = proceeds - entry_value

        trades.append({
            "entry": entry_px,
            "exit": final_price,
            "pnl": pnl,
            "reason": "end_of_data"
        })

        cash += proceeds
        equity[-1] = cash

    eq = pd.Series(equity, index=df.index[:len(equity)])
    returns = eq.pct_change().dropna()

    total_return = (eq.iloc[-1] - init_cash) / init_cash

    if returns.std() == 0 or np.isnan(returns.std()):
        sharpe = 0.0
    else:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(24 * 365)

    max_dd = ((eq - eq.cummax()) / eq.cummax()).min()
    win_rate = sum(1 for t in trades if t["pnl"] > 0) / len(trades) if trades else 0.0

    stopped_out = sum(1 for t in trades if t["reason"] == "trailing_stop")
    signal_exits = sum(1 for t in trades if t["reason"] == "signal")
    final_exits = sum(1 for t in trades if t["reason"] == "end_of_data")

    print(f"\n{'='*50}  BACKTEST RESULTS  {'='*50}")
    print(f"  💰 Initial Capital   : ${init_cash:,.0f}")
    print(f"  💵 Final Equity      : ${eq.iloc[-1]:,.2f}")
    print(f"  📈 Total Return      : {total_return:.2%}")
    print(f"  ⚡ Sharpe Ratio      : {sharpe:.4f}")
    print(f"  📉 Max Drawdown      : {max_dd:.2%}")
    print(f"  🏆 Win Rate          : {win_rate:.2%}")
    print(f"  🔄 Total Trades      : {len(trades)}")
    print(f"  🛑 Trailing Stops    : {stopped_out}")
    print(f"  🎯 Signal Exits      : {signal_exits}")
    print(f"  🏁 Final Exits       : {final_exits}")
    print(f"  ⏸️ Cooldown Bars     : {cooldown_bars}")
    print(f"  📐 Position Size     : {position_pct:.0%}")
    print(f"  📊 Trend Filtered    : {trend_filtered}")
    print(f"  🤐 Low-Conf Skips    : {low_conf_skips}")
    print(f"{'='*110}\n")

    os.makedirs("data", exist_ok=True)
    eq.to_csv("data/equity_curve.csv", header=["equity"])
    print("💾 Equity curve saved → data/equity_curve.csv")

    return eq, trades


if __name__ == "__main__":
    config = load_config()
    run_backtest(config)
