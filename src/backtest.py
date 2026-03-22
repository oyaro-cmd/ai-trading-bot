import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
import yaml


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def run_backtest(config):
    df  = pd.read_csv(config['data']['processed_path'], index_col=0, parse_dates=True)
    xgb = joblib.load(config['model']['xgb_path'])

    features      = config['model']['features']
    X             = df[features]
    proba         = xgb.predict_proba(X)
    df['pred']    = xgb.predict(X)
    df['conf']    = proba.max(axis=1)

    cfg      = config['backtest']
    cash     = float(cfg['init_cash'])
    fees     = cfg['fees']
    min_conf = config['risk']['min_confidence']

    equity       = [cash]
    trades       = []
    position     = 0.0
    entry_px     = 0.0
    peak_equity  = cash
    trailing_pct = 0.15   # 15% trailing stop from cost basis

    for i in range(len(df) - 1):
        row      = df.iloc[i]
        next_row = df.iloc[i + 1]
        price    = float(row['Close'])
        signal   = int(row['pred'])
        conf     = float(row['conf'])

        # --- Trailing stop check (runs every candle while in position) ---
        if position > 0:
            current_value = position * price
            cost_basis    = position * entry_px
            drawdown_pct  = (current_value - cost_basis) / cost_basis

            if drawdown_pct <= -trailing_pct:
                proceeds = position * price * (1 - fees)
                pnl      = proceeds - cost_basis
                trades.append({
                    "entry":  entry_px,
                    "exit":   price,
                    "pnl":    pnl,
                    "reason": "trailing_stop"
                })
                cash     = proceeds
                position = 0.0
                entry_px = 0.0
                equity.append(cash)
                continue

        # --- Skip low confidence candles ---
        if conf < min_conf:
            equity.append(cash + position * float(next_row['Close']))
            continue

        # --- BUY ---
        if signal == 1 and position == 0:
            position = (cash * (1 - fees)) / price
            entry_px = price
            cash     = 0.0

        # --- SELL ---
        elif signal == 0 and position > 0:
            proceeds = position * price * (1 - fees)
            pnl      = proceeds - (position * entry_px)
            trades.append({
                "entry":  entry_px,
                "exit":   price,
                "pnl":    pnl,
                "reason": "signal"
            })
            cash     = proceeds
            position = 0.0
            entry_px = 0.0

        current_equity = cash + position * float(next_row['Close'])
        peak_equity    = max(peak_equity, current_equity)
        equity.append(current_equity)

    # --- Final liquidation if still holding ---
    if position > 0:
        final_price = float(df['Close'].iloc[-1])
        proceeds    = position * final_price * (1 - fees)
        pnl         = proceeds - (position * entry_px)
        trades.append({
            "entry":  entry_px,
            "exit":   final_price,
            "pnl":    pnl,
            "reason": "end_of_data"
        })
        cash        = proceeds
        equity[-1]  = cash

    # --- Metrics ---
    eq      = pd.Series(equity, index=df.index[:len(equity)])
    returns = eq.pct_change().dropna()

    total_return = (equity[-1] - cfg['init_cash']) / cfg['init_cash']
    sharpe       = (returns.mean() / returns.std()) * np.sqrt(24 * 365)
    max_dd       = ((eq - eq.cummax()) / eq.cummax()).min()
    win_rate     = sum(1 for t in trades if t['pnl'] > 0) / len(trades) if trades else 0

    stopped_out  = sum(1 for t in trades if t['reason'] == 'trailing_stop')
    signal_exits = sum(1 for t in trades if t['reason'] == 'signal')

    print(f"\n{'='*50}  BACKTEST RESULTS  {'='*50}")
    print(f"  💰 Initial Capital   : ${cfg['init_cash']:,.0f}")
    print(f"  💵 Final Equity      : ${equity[-1]:,.2f}")
    print(f"  📈 Total Return      : {total_return:.2%}")
    print(f"  ⚡ Sharpe Ratio      : {sharpe:.4f}")
    print(f"  📉 Max Drawdown      : {max_dd:.2%}")
    print(f"  🏆 Win Rate          : {win_rate:.2%}")
    print(f"  🔄 Total Trades      : {len(trades)}")
    print(f"  🛑 Trailing Stops    : {stopped_out}")
    print(f"  🎯 Signal Exits      : {signal_exits}")
    print(f"{'='*110}\n")

    eq.to_csv("data/equity_curve.csv", header=["equity"])
    print("💾 Equity curve saved → data/equity_curve.csv")

    return eq, trades


if __name__ == "__main__":
    config = load_config()
    run_backtest(config)
