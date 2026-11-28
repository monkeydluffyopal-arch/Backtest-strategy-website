from datetime import date, timedelta

import pandas as pd
import streamlit as st

from backtest import compute_metrics, run_backtest
from charts import (
    entry_timing_heatmap,
    equity_chart,
    monthly_return_heatmap,
    price_chart,
)
from data_loader import (
    DEFAULT_TICKERS,
    INTRADAY_INTERVALS,
    MAX_DAYS,
    load_historical_data,
    validate_inputs,
)
from strategies import STRATEGIES

st.title("📈 Strategy Backtester")
st.caption("Next-bar open execution · ATR sizing · Stop Loss, Take Profit & fees")

invl = list(MAX_DAYS.keys())
strategies = list(STRATEGIES.keys())
today = date.today()

if "bt_start_date" not in st.session_state:
    st.session_state["bt_start_date"] = today - timedelta(days=5 * 365)

with st.sidebar:
    st.header("Market Data")
    tick = st.selectbox(
        label="Asset Ticker",
        options=DEFAULT_TICKERS,
        accept_new_options=True,
        index=0,
        placeholder="Select or type a ticker (e.g., SPY)",
    )

    l, r = st.columns(2)
    start_date = l.date_input("Start date", max_value=today, key="bt_start_date")
    end_date = r.date_input("End date", value=today, max_value=today, key="bt_end_date")
    data_interval = st.selectbox(
        label="Interval",
        options=invl,
        index=invl.index("1d"),
        placeholder="Select an interval",
    )

    st.divider()

    st.header("Strategy")
    strat = st.selectbox(
        label="Strategy",
        options=strategies,
        index=0,
        placeholder="Select a strategy",
    )

    params = {}
    if strat:
        params_ui, signal_fn, min_bars_fn = STRATEGIES[strat]
        params = params_ui()

    st.divider()

    st.header("Capital & Risk")
    capital = st.number_input(
        "Initial capital ($)",
        min_value=100.0,
        value=10000.0,
        step=1000.0,
        format="%.2f",
    )
    risk_pct = st.number_input(
        "Risk per trade (%)",
        min_value=0.1,
        max_value=100.0,
        value=1.0,
        step=0.5,
        help="Account percentage risked per trade if Stop Loss is hit.",
    )
    rl, rr_col = st.columns(2)
    atr_mult = rl.number_input(
        "Stop loss (X × ATR)",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
    )
    tp_mult = rr_col.number_input(
        "Take profit (Y × SL)",
        min_value=0.0,
        max_value=20.0,
        value=1.5,
        step=0.25,
        help="Reward multiple of Stop Loss distance (0 disables Take Profit).",
    )
    al, fl = st.columns(2)
    atr_len = al.number_input("ATR period", min_value=2, max_value=100, value=14)
    fee_pct = fl.number_input(
        "Fee (% / side)",
        min_value=0.0,
        max_value=5.0,
        value=0.05,
        step=0.01,
        format="%.2f",
        help="Commission/slippage applied to notional value on entry and exit.",
    )


# ---------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------
errors = validate_inputs(tick, data_interval, strat, params, start_date, end_date, today)
if errors:
    for msg in errors:
        st.error(msg, icon="🚨")
    if data_interval in MAX_DAYS and MAX_DAYS[data_interval] is not None:
        limit = MAX_DAYS[data_interval]
        earliest = today - timedelta(days=limit)
        if start_date < earliest:
            st.button(
                f"Use max lookback for `{data_interval}` ({earliest})",
                on_click=lambda d=earliest: st.session_state.__setitem__("bt_start_date", d),
            )
    st.stop()

tick = tick.strip().upper()

# ---------------------------------------------------------------
# Load data
# ---------------------------------------------------------------
with st.spinner(f"Loading {tick} ({data_interval})..."):
    data, err_msg = load_historical_data(tick, start_date, end_date, data_interval)

if err_msg:
    st.error(err_msg, icon="🚨")
    st.stop()

min_bars = min_bars_fn(params)
if len(data) < min_bars:
    st.error(
        f"{strat} requires at least {min_bars} bars, but only {len(data)} were returned. "
        "Extend the date range or reduce indicator lookback.",
        icon="🚨",
    )
    st.stop()

tz_note = " · America/Toronto" if data_interval in INTRADAY_INTERVALS else ""
st.caption(
    f"✅ {len(data):,} bars · **{tick}** (`{data_interval}`{tz_note}) · "
    f"{data.index[0]:%Y-%m-%d %H:%M} → {data.index[-1]:%Y-%m-%d %H:%M}"
)

# ---------------------------------------------------------------
# Generate signals & run backtest
# ---------------------------------------------------------------
try:
    result = signal_fn(data, **params)
except Exception as err:
    st.error(f"Could not calculate {strat}: {err}", icon="🚨")
    st.stop()

equity, trades = run_backtest(
    result,
    capital=capital,
    risk_pct=risk_pct,
    atr_mult=atr_mult,
    atr_len=atr_len,
    take_profit_mult=tp_mult,
    fee_pct=fee_pct,
)
m = compute_metrics(equity, trades, capital)

st.session_state["backtest"] = {
    "tick": tick,
    "start_date": start_date,
    "end_date": end_date,
    "interval": data_interval,
    "strat": strat,
    "params": params,
    "capital": capital,
    "risk_pct": risk_pct,
    "atr_mult": atr_mult,
    "tp_mult": tp_mult,
    "atr_len": atr_len,
    "fee_pct": fee_pct,
    "data": data,
}

# ---------------------------------------------------------------
# KPI Metrics
# ---------------------------------------------------------------
r1 = st.columns(4, gap="small")
r1[0].metric(
    "Final Equity",
    f"${m['final_equity']:,.2f}",
    f"{m['total_return']:+.2f}%",
    border=True,
)
r1[1].metric(
    "Net Profit",
    f"${m['total_net_profit']:,.2f}",
    f"Gross: ${m['gross_profit']:,.2f}",
    delta_color="off",
    border=True,
)
r1[2].metric(
    "Total Paid Fees",
    f"${m['total_fees']:,.2f}",
    f"{fee_pct:.2f}% / side",
    delta_color="off",
    border=True,
)
r1[3].metric(
    "Expectancy / Trade",
    f"${m['expectancy']:,.2f}",
    f"{m['n_trades']} trades",
    delta_color="off",
    border=True,
)

r2 = st.columns(4, gap="small")
r2[0].metric("Buy & Hold (0% fee)", f"{m['benchmark']:+.2f}%", border=True)
r2[1].metric("Sharpe Ratio", f"{m['sharpe']:.2f}", border=True)
r2[2].metric("Max Drawdown", f"{m['max_dd']:.2f}%", border=True)
r2[3].metric("Max Underwater", m["max_underwater_str"], border=True)

r3 = st.columns(4, gap="small")
be_note = (
    f"Break-even WR: {m['breakeven_win_rate']:.1f}%"
    if pd.notna(m["breakeven_win_rate"])
    else "Break-even WR: N/A"
)
r3[0].metric("Win Rate", f"{m['win_rate']:.2f}%", be_note, delta_color="off", border=True)
r3[1].metric(
    "Avg Win / Avg Loss",
    "N/A" if pd.isna(m["rr"]) else f"{m['rr']:.2f}",
    f"${m['avg_win']:,.2f} / ${m['avg_loss']:,.2f}",
    delta_color="off",
    border=True,
)
r3[2].metric(
    "Win / Loss Streak",
    f"{m['max_win_streak']}W / {m['max_loss_streak']}L",
    border=True,
)
r3[3].metric("Avg. Holding Time", m["avg_holding_str"], border=True)

if m["n_trades"] == 0:
    st.warning("No trades triggered in this period. Try a wider date range or different parameters.")

# ---------------------------------------------------------------
# Tabs & Charts
# ---------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Candlestick & Signals",
        "Equity Curve",
        "Performance Heatmaps",
        "Trade Log",
        "Backtest Data",
    ]
)

with tab1:
    st.plotly_chart(price_chart(result, trades), width="stretch")

with tab2:
    st.plotly_chart(equity_chart(equity), width="stretch")

with tab3:
    m_fig = monthly_return_heatmap(equity)
    if m_fig is not None:
        st.plotly_chart(m_fig, width="stretch")
    else:
        st.info("Not enough monthly history to render the Monthly Return Heatmap.")

    st.divider()

    e_fig = entry_timing_heatmap(trades, data, data_interval)
    if e_fig is not None:
        st.plotly_chart(e_fig, width="stretch")
    elif data_interval not in INTRADAY_INTERVALS:
        st.info(
            "Entry Timing Heatmap (Toronto time) is only available for intraday intervals "
            "(e.g., `30m`, `15m`, `1h`)."
        )
    else:
        st.info("No entries occurred to populate the Entry Timing Heatmap.")

with tab4:
    if trades.empty:
        st.info("No closed trades to display.")
    else:
        display_trades = trades.copy()
        display_trades["Holding Time"] = display_trades["Holding Time"].apply(
            lambda td: f"{td.days}d {td.seconds // 3600}h" if pd.notna(td) else "0h"
        )
        st.caption(f"{m['n_trades']} closed trades")
        st.dataframe(
            display_trades,
            width="stretch",
            hide_index=True,
            column_config={
                "Entry date": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                "Exit date": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                "Entry price": st.column_config.NumberColumn(format="$%.2f"),
                "Exit price": st.column_config.NumberColumn(format="$%.2f"),
                "Shares": st.column_config.NumberColumn(format="%.4f"),
                "Gross PnL ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Fees ($)": st.column_config.NumberColumn(format="$%.2f"),
                "PnL ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Return (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

with tab5:
    bt_data = result.join(equity).rename(
        columns={
            "position": "Signal (1=long)",
            "Strategy": "Strategy Equity ($)",
            "Buy & Hold": "Buy & Hold Equity ($)",
        }
    )
    st.caption(f"{len(bt_data):,} rows × {bt_data.shape[1]} columns")
    st.dataframe(bt_data.round(4), width="stretch", height=450)

    st.download_button(
        "⬇️ Download CSV",
        bt_data.to_csv().encode("utf-8"),
        file_name=f"{tick}_{strat.replace(' ', '_')}_backtest.csv",
        mime="text/csv",
    )
