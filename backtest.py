"""
backtest.py
-----------
Turns a strategy's "position" column (1 = want to be long, 0 = flat) into
actual trades, an equity curve, and comprehensive performance statistics.

Execution & Risk Rules
- No lookahead bias: a signal from bar t's close is executed at bar t+1's OPEN.
- Position sizing: risk Z% of current cash per trade, where the per-share risk
  is the stop-loss distance (X * ATR). Capped by available cash after entry
  fees (no leverage).
- Trading fees: applied on both entry and exit notional value (default 0.05%).
- Stop loss & Take profit:
  * Stop loss = entry_price - (X * ATR).
  * Take profit = entry_price + Y * (X * ATR), where Y defaults to 1.5.
  * Conservative intrabar priority: if a bar touches both SL and TP, Stop Loss
    is triggered first.
  * Gap handling: exits at min(Open, stop) for SL and max(Open, tp) for TP.
- Re-entry cooldown: after exiting via Stop Loss or Take Profit, wait for the
  strategy signal to turn off (0) and on (1) again before re-entering.
"""

import numpy as np
import pandas as pd

try:
    import pandas_ta as ta
except ImportError:
    import pandas_ta_classic as ta


def format_duration(td: pd.Timedelta | None) -> str:
    """Format a Timedelta into a compact human-readable string (e.g., '3d 4h')."""
    if td is None or pd.isna(td):
        return "0h"
    total_seconds = max(int(td.total_seconds()), 0)
    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    if days > 0:
        return f"{days}d {hours}h" if hours > 0 else f"{days}d"
    if hours > 0:
        return f"{hours}h {minutes}m" if minutes > 0 else f"{hours}h"
    return f"{minutes}m"


def run_backtest(
    df: pd.DataFrame,
    capital: float,
    risk_pct: float,
    atr_mult: float,
    atr_len: int = 14,
    take_profit_mult: float = 1.5,
    fee_pct: float = 0.05,
):
    """Run candle-driven long-only backtest and return (equity_df, trades_df)."""
    df = df.copy()
    atr = ta.atr(df["High"], df["Low"], df["Close"], length=atr_len)
    df["ATR_risk"] = atr if atr is not None else np.nan

    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    sig = df["position"].fillna(0).to_numpy()
    atr_v = df["ATR_risk"].to_numpy(dtype=float)
    dates = df.index
    fee_rate = max(float(fee_pct), 0.0) / 100.0

    cash = float(capital)
    shares = 0.0
    entry_px = 0.0
    entry_fee = 0.0
    stop = 0.0
    tp = None
    entry_date = None
    exited_early = False

    equity = np.empty(len(df), dtype=float)
    equity[0] = cash
    trades = []

    def close_trade(i: int, px: float, reason: str):
        nonlocal cash, shares, entry_fee
        exit_fee = shares * px * fee_rate
        cash += shares * px - exit_fee
        gross_pnl = shares * (px - entry_px)
        total_fees = entry_fee + exit_fee
        net_pnl = gross_pnl - total_fees
        cost_basis = shares * entry_px + entry_fee
        ret_pct = (net_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0

        trades.append({
            "Entry date": entry_date,
            "Entry price": entry_px,
            "Exit date": dates[i],
            "Exit price": px,
            "Shares": shares,
            "Gross PnL ($)": gross_pnl,
            "Fees ($)": total_fees,
            "PnL ($)": net_pnl,
            "Return (%)": ret_pct,
            "Holding Time": dates[i] - entry_date,
            "Exit reason": reason,
        })
        shares = 0.0
        entry_fee = 0.0

    for i in range(1, len(df)):
        want_long = sig[i - 1] == 1  # previous bar's close signal -> current bar's open

        if not want_long:
            exited_early = False

        # 1) Act on signal at the open
        if shares > 0 and not want_long:
            close_trade(i, o[i], "Signal")
        elif (
            shares == 0
            and want_long
            and not exited_early
            and np.isfinite(atr_v[i - 1])
            and atr_v[i - 1] > 0
            and o[i] > 0
        ):
            stop_dist = atr_mult * atr_v[i - 1]
            risk_budget = cash * (risk_pct / 100.0)
            size = risk_budget / stop_dist if stop_dist > 0 else 0.0
            max_affordable = cash / (o[i] * (1.0 + fee_rate))
            size = min(size, max_affordable)

            if size > 0:
                shares = size
                entry_px = o[i]
                entry_date = dates[i]
                entry_fee = shares * entry_px * fee_rate
                cash -= shares * entry_px + entry_fee
                stop = entry_px - stop_dist
                tp = (entry_px + take_profit_mult * stop_dist) if take_profit_mult > 0 else None

        # 2) Intrabar Stop Loss / Take Profit (SL checked first for conservative fill)
        if shares > 0:
            if l[i] <= stop:
                close_trade(i, min(o[i], stop), "Stop loss")
                exited_early = True
            elif tp is not None and h[i] >= tp:
                close_trade(i, max(o[i], tp), "Take profit")
                exited_early = True

        equity[i] = cash + shares * c[i]

    # Close any open position at the final bar so stats include it
    if shares > 0:
        close_trade(len(df) - 1, c[-1], "End of data")
        equity[-1] = cash

    eq = pd.DataFrame(index=dates)
    eq["Strategy"] = equity
    eq["Buy & Hold"] = capital * df["Close"] / df["Close"].iloc[0]
    eq["Drawdown (%)"] = (eq["Strategy"] / eq["Strategy"].cummax() - 1.0) * 100.0
    return eq, pd.DataFrame(trades)


def _compute_streaks(pnl_series: pd.Series) -> tuple[int, int]:
    """Return (max_winning_streak, max_losing_streak)."""
    max_win = max_loss = cur_win = cur_loss = 0
    for pnl in pnl_series:
        if pnl > 0:
            cur_win += 1
            cur_loss = 0
            max_win = max(max_win, cur_win)
        else:
            cur_loss += 1
            cur_win = 0
            max_loss = max(max_loss, cur_loss)
    return max_win, max_loss


def _compute_max_underwater(eq: pd.DataFrame) -> pd.Timedelta:
    """Return longest duration spent below a previous equity peak."""
    if eq.empty:
        return pd.Timedelta(0)
    strategy_eq = eq["Strategy"]
    peaks = strategy_eq.cummax()
    is_at_peak = strategy_eq >= peaks - 1e-9

    max_dur = pd.Timedelta(0)
    peak_time = eq.index[0]
    for ts, at_peak in zip(eq.index, is_at_peak):
        if at_peak:
            max_dur = max(max_dur, ts - peak_time)
            peak_time = ts
    max_dur = max(max_dur, eq.index[-1] - peak_time)
    return max_dur


def compute_metrics(eq: pd.DataFrame, trades: pd.DataFrame, capital: float) -> dict:
    """Compute portfolio, risk, fee, and trade-level performance statistics."""
    final = float(eq["Strategy"].iloc[-1])
    total_net_profit = final - capital
    total_return = (final / capital - 1.0) * 100.0
    benchmark = (float(eq["Buy & Hold"].iloc[-1]) / capital - 1.0) * 100.0

    # Estimate bars per year from actual data span -> works across intervals
    total_seconds = (eq.index[-1] - eq.index[0]).total_seconds()
    years = max(total_seconds / (365.25 * 86400), 1e-9)
    bars_per_year = len(eq) / years
    rets = eq["Strategy"].pct_change().dropna()
    std = rets.std()
    sharpe = (rets.mean() / std * np.sqrt(bars_per_year)) if std > 0 else 0.0

    max_underwater_td = _compute_max_underwater(eq)

    n = len(trades)
    if n > 0:
        pnl = trades["PnL ($)"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]

        win_rate = len(wins) / n * 100.0
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 0.0
        rr = (avg_win / avg_loss) if (len(wins) > 0 and len(losses) > 0 and avg_loss > 0) else np.nan
        breakeven_wr = (100.0 / (1.0 + rr)) if (pd.notna(rr) and rr > 0) else np.nan

        expectancy = float(pnl.mean())
        total_fees = float(trades["Fees ($)"].sum()) if "Fees ($)" in trades.columns else 0.0
        gross_profit = float(trades["Gross PnL ($)"].sum()) if "Gross PnL ($)" in trades.columns else total_net_profit
        max_win_streak, max_loss_streak = _compute_streaks(pnl)

        if "Holding Time" in trades.columns:
            avg_hold_td = trades["Holding Time"].mean()
        else:
            avg_hold_td = (trades["Exit date"] - trades["Entry date"]).mean()
    else:
        win_rate = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        rr = np.nan
        breakeven_wr = np.nan
        expectancy = 0.0
        total_fees = 0.0
        gross_profit = 0.0
        max_win_streak = 0
        max_loss_streak = 0
        avg_hold_td = pd.Timedelta(0)

    return {
        "final_equity": final,
        "total_net_profit": total_net_profit,
        "total_return": total_return,
        "benchmark": benchmark,
        "sharpe": float(sharpe),
        "max_dd": float(eq["Drawdown (%)"].min()),
        "win_rate": float(win_rate),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "rr": rr,
        "breakeven_win_rate": breakeven_wr,
        "expectancy": expectancy,
        "total_fees": total_fees,
        "gross_profit": gross_profit,
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "max_underwater_days": max_underwater_td.total_seconds() / 86400.0,
        "max_underwater_str": format_duration(max_underwater_td),
        "avg_holding_hours": avg_hold_td.total_seconds() / 3600.0 if pd.notna(avg_hold_td) else 0.0,
        "avg_holding_str": format_duration(avg_hold_td),
        "n_trades": n,
    }
