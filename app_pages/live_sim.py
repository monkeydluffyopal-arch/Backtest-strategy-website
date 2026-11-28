"""
live_sim.py (Live Simulation Page)
----------------------------------
Candle-driven paper trading simulation using live Yahoo Finance OHLCV feeds.
Locks session parameters once started and executes signals strictly on closed
candles while marking open positions to the latest live candle price.
"""

import numpy as np
import pandas as pd
import streamlit as st

try:
    import pandas_ta as ta
except ImportError:
    import pandas_ta_classic as ta

from charts import price_chart
from data_loader import (
    DEFAULT_TICKERS,
    INTRADAY_INTERVALS,
    MAX_DAYS,
    load_live_data,
    validate_inputs,
)
from strategies import STRATEGIES

st.title("⚡ Live Paper Trading")
st.caption("Candle-driven execution on closed bars · Real-time mark-to-market PnL")

invl = list(MAX_DAYS.keys())
strategies = list(STRATEGIES.keys())

with st.sidebar:
    st.header("Live Feed")
    tick = st.selectbox(
        label="Asset Ticker",
        options=DEFAULT_TICKERS,
        accept_new_options=True,
        index=0,
        placeholder="Select or type a ticker",
        key="live_tick",
    )
    data_interval = st.selectbox(
        label="Interval",
        options=invl,
        index=invl.index("1m"),
        key="live_invl",
    )
    poll_seconds = st.number_input(
        "Auto-refresh (sec)",
        min_value=10,
        max_value=300,
        value=30,
        step=5,
        key="live_poll",
    )

    st.divider()

    st.header("Strategy")
    strat = st.selectbox(
        label="Strategy",
        options=strategies,
        index=0,
        key="live_strat",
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
        key="live_cap",
    )
    risk_pct = st.number_input(
        "Risk per trade (%)",
        min_value=0.1,
        max_value=100.0,
        value=1.0,
        step=0.5,
        key="live_risk",
    )
    rl, rr_col = st.columns(2)
    atr_mult = rl.number_input(
        "Stop loss (X × ATR)",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
        key="live_sl",
    )
    tp_mult = rr_col.number_input(
        "Take profit (Y × SL)",
        min_value=0.0,
        max_value=20.0,
        value=1.5,
        step=0.25,
        key="live_tp",
    )
    al, fl = st.columns(2)
    atr_len = al.number_input("ATR period", min_value=2, max_value=100, value=14, key="live_atr")
    fee_pct = fl.number_input(
        "Fee (% / side)",
        min_value=0.0,
        max_value=5.0,
        value=0.05,
        step=0.01,
        format="%.2f",
        key="live_fee",
    )


errors = validate_inputs(tick, data_interval, strat, params)
if errors:
    for msg in errors:
        st.error(msg, icon="🚨")
    st.stop()

tick = tick.strip().upper()


def _init_sim_state(anchor_ts: pd.Timestamp) -> dict:
    return {
        "running": True,
        "ticker": tick,
        "interval": data_interval,
        "strategy": strat,
        "params": dict(params),
        "initial_capital": float(capital),
        "risk_pct": float(risk_pct),
        "atr_mult": float(atr_mult),
        "tp_mult": float(tp_mult),
        "atr_len": int(atr_len),
        "fee_pct": float(fee_pct),
        "cash": float(capital),
        "total_fees": 0.0,
        "exited_early": False,
        "last_bar_ts": anchor_ts,
        "position": None,
        "closed_trades": [],
        "equity_history": [{"Time": anchor_ts, "Equity": float(capital)}],
    }


def _close_live_position(
    sim: dict, exit_ts: pd.Timestamp, exit_px: float, reason: str, fee_rate: float
):
    pos = sim["position"]
    shares = pos["shares"]
    exit_fee = shares * exit_px * fee_rate
    sim["cash"] += shares * exit_px - exit_fee
    sim["total_fees"] += exit_fee

    gross_pnl = shares * (exit_px - pos["entry_price"])
    total_fee = pos["entry_fee"] + exit_fee
    net_pnl = gross_pnl - total_fee
    cost_basis = shares * pos["entry_price"] + pos["entry_fee"]
    ret_pct = (net_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0

    sim["closed_trades"].append(
        {
            "Entry date": pos["entry_date"],
            "Entry price": pos["entry_price"],
            "Exit date": exit_ts,
            "Exit price": exit_px,
            "Shares": shares,
            "Gross PnL ($)": gross_pnl,
            "Fees ($)": total_fee,
            "PnL ($)": net_pnl,
            "Return (%)": ret_pct,
            "Holding Time": exit_ts - pos["entry_date"],
            "Exit reason": reason,
        }
    )
    sim["position"] = None


def _step_live_candles(sim: dict, closed_df_sig: pd.DataFrame):
    """Execute signals strictly on newly closed candles after sim['last_bar_ts']."""
    if len(closed_df_sig) < 2:
        return

    fee_rate = max(sim["fee_pct"], 0.0) / 100.0
    last_ts = sim["last_bar_ts"]
    new_bars = closed_df_sig[closed_df_sig.index > last_ts]
    if new_bars.empty:
        return

    all_idx = closed_df_sig.index
    for ts in new_bars.index:
        pos_i = all_idx.get_loc(ts)
        if pos_i == 0:
            sim["last_bar_ts"] = ts
            continue

        prev_row = closed_df_sig.iloc[pos_i - 1]
        cur_row = closed_df_sig.iloc[pos_i]
        want_long = int(prev_row["position"]) == 1 if pd.notna(prev_row["position"]) else False
        atr_prev = float(prev_row["ATR_risk"]) if pd.notna(prev_row["ATR_risk"]) else np.nan
        o_px = float(cur_row["Open"])
        h_px = float(cur_row["High"])
        l_px = float(cur_row["Low"])
        c_px = float(cur_row["Close"])

        if not want_long:
            sim["exited_early"] = False

        # 1) Signal action at bar open
        open_pos = sim["position"]
        if open_pos is not None and not want_long:
            _close_live_position(sim, ts, o_px, "Signal", fee_rate)
            open_pos = None
        elif (
            open_pos is None
            and want_long
            and not sim["exited_early"]
            and np.isfinite(atr_prev)
            and atr_prev > 0
            and o_px > 0
        ):
            stop_dist = sim["atr_mult"] * atr_prev
            size = (sim["cash"] * (sim["risk_pct"] / 100.0)) / stop_dist
            max_aff = sim["cash"] / (o_px * (1.0 + fee_rate))
            size = min(size, max_aff)
            if size > 0:
                entry_fee = size * o_px * fee_rate
                sim["cash"] -= size * o_px + entry_fee
                sim["total_fees"] += entry_fee
                sim["position"] = {
                    "entry_date": ts,
                    "entry_price": o_px,
                    "shares": size,
                    "entry_fee": entry_fee,
                    "stop": o_px - stop_dist,
                    "tp": (o_px + sim["tp_mult"] * stop_dist) if sim["tp_mult"] > 0 else None,
                }

        # 2) Intrabar SL/TP check (SL first for conservative fill)
        open_pos = sim["position"]
        if open_pos is not None:
            if l_px <= open_pos["stop"]:
                _close_live_position(sim, ts, min(o_px, open_pos["stop"]), "Stop loss", fee_rate)
                sim["exited_early"] = True
            elif open_pos["tp"] is not None and h_px >= open_pos["tp"]:
                _close_live_position(sim, ts, max(o_px, open_pos["tp"]), "Take profit", fee_rate)
                sim["exited_early"] = True

        cur_shares = sim["position"]["shares"] if sim["position"] is not None else 0.0
        sim["equity_history"].append({"Time": ts, "Equity": sim["cash"] + cur_shares * c_px})
        sim["last_bar_ts"] = ts


# ---------------------------------------------------------------
# Controls
# ---------------------------------------------------------------
sim = st.session_state.get("live_sim")
is_running = bool(sim and sim.get("running"))

ctrl_cols = st.columns([1.4, 1.0, 1.0, 2.6])
if not is_running:
    start_clicked = ctrl_cols[0].button("▶️ Start Paper Trading", type="primary", width="stretch")
    stop_clicked = False
else:
    start_clicked = False
    stop_clicked = ctrl_cols[0].button("⏹️ Stop Paper Trading", type="secondary", width="stretch")

refresh_clicked = ctrl_cols[1].button("🔄 Refresh Now", width="stretch")
reset_clicked = ctrl_cols[2].button("🗑️ Reset", width="stretch")

if reset_clicked:
    st.session_state.pop("live_sim", None)
    st.rerun()

if stop_clicked and sim:
    sim["running"] = False
    st.rerun()

if start_clicked:
    with st.spinner(f"Connecting live feed for {tick} ({data_interval})..."):
        init_df, err_msg = load_live_data(tick, data_interval)
    if err_msg:
        st.error(err_msg, icon="🚨")
        st.stop()
    if len(init_df) < min_bars_fn(params) + 2:
        st.error(
            f"{strat} requires at least {min_bars_fn(params) + 2} bars, "
            f"but only {len(init_df)} live bars were returned.",
            icon="🚨",
        )
        st.stop()

    # Anchor on the last fully closed bar (iloc[-2]); iloc[-1] is the live forming candle
    anchor = init_df.index[-2]
    st.session_state["live_sim"] = _init_sim_state(anchor)
    st.rerun()


def _render_live_dashboard():
    sim_state = st.session_state.get("live_sim")

    # Use locked session config when a session exists; otherwise preview sidebar config
    active_tick = sim_state["ticker"] if sim_state else tick
    active_interval = sim_state["interval"] if sim_state else data_interval
    active_strat = sim_state["strategy"] if sim_state else strat
    active_params = sim_state["params"] if sim_state else params
    active_atr_len = sim_state["atr_len"] if sim_state else atr_len

    if sim_state and (
        tick != active_tick
        or data_interval != active_interval
        or strat != active_strat
        or params != active_params
    ):
        st.info(
            f"Session is locked to **{active_tick}** (`{active_interval}`) · **{active_strat}**. "
            "Click **Reset** to apply new sidebar settings.",
            icon="🔒",
        )

    live_df, err_msg = load_live_data(active_tick, active_interval)
    if err_msg:
        st.error(err_msg, icon="🚨")
        return

    _, active_sig_fn, active_min_bars_fn = STRATEGIES[active_strat]
    if len(live_df) < active_min_bars_fn(active_params) + 1:
        st.error(
            f"{active_strat} requires at least {active_min_bars_fn(active_params) + 1} bars, "
            f"got {len(live_df)}.",
            icon="🚨",
        )
        return

    try:
        df_sig = active_sig_fn(live_df, **active_params)
        atr_series = ta.atr(df_sig["High"], df_sig["Low"], df_sig["Close"], length=active_atr_len)
        df_sig["ATR_risk"] = atr_series if atr_series is not None else np.nan
    except Exception as exc:
        st.error(f"Indicator error: {exc}", icon="🚨")
        return

    closed_bars = df_sig.iloc[:-1]  # all completed candles
    if sim_state and sim_state.get("running"):
        _step_live_candles(sim_state, closed_bars)

    latest_ts = df_sig.index[-1]
    latest_close = float(df_sig["Close"].iloc[-1])
    closed_sig = (
        int(closed_bars["position"].iloc[-1])
        if not closed_bars.empty and pd.notna(closed_bars["position"].iloc[-1])
        else 0
    )

    tz_label = "America/Toronto" if active_interval in INTRADAY_INTERVALS else "Exchange Date"
    st.caption(
        f"**{active_tick}** (`{active_interval}` · {tz_label}) · "
        f"Latest Bar: **{latest_ts:%Y-%m-%d %H:%M}** · "
        f"Mark Price: **${latest_close:,.2f}** · "
        f"Last Closed Signal: **{'LONG (1)' if closed_sig == 1 else 'FLAT (0)'}**"
    )

    if not sim_state:
        st.info(
            "Configure your ticker, interval, strategy, and risk settings in the sidebar, "
            "then click **Start Paper Trading**.",
        )
        st.plotly_chart(price_chart(df_sig.tail(150), pd.DataFrame()), width="stretch")
        return

    open_pos = sim_state["position"]
    closed_df = pd.DataFrame(sim_state["closed_trades"])
    unrealized = (
        open_pos["shares"] * (latest_close - open_pos["entry_price"]) - open_pos["entry_fee"]
        if open_pos is not None
        else 0.0
    )
    pos_value = open_pos["shares"] * latest_close if open_pos is not None else 0.0
    current_equity = sim_state["cash"] + pos_value
    realized = float(closed_df["PnL ($)"].sum()) if not closed_df.empty else 0.0
    total_ret = (current_equity / sim_state["initial_capital"] - 1.0) * 100.0

    m1, m2, m3, m4, m5 = st.columns(5, gap="small")
    m1.metric("Current Equity", f"${current_equity:,.2f}", f"{total_ret:+.2f}%", border=True)
    m2.metric("Cash Balance", f"${sim_state['cash']:,.2f}", border=True)
    m3.metric("Realized PnL", f"${realized:,.2f}", f"{len(closed_df)} closed", delta_color="off", border=True)
    m4.metric("Unrealized PnL", f"${unrealized:,.2f}", "incl. entry fee", delta_color="off", border=True)
    m5.metric("Total Paid Fees", f"${sim_state['total_fees']:,.2f}", border=True)

    st.subheader("Open Position")
    if open_pos is None:
        st.info("No open position — waiting for next closed-bar entry signal.")
    else:
        entry_val = open_pos["shares"] * open_pos["entry_price"]
        pnl_pct = (unrealized / (entry_val + open_pos["entry_fee"])) * 100.0 if entry_val > 0 else 0.0
        pos_table = pd.DataFrame(
            [
                {
                    "Ticker": sim_state["ticker"],
                    "Opened At": open_pos["entry_date"],
                    "Shares": open_pos["shares"],
                    "Position Value ($)": pos_value,
                    "Entry Price ($)": open_pos["entry_price"],
                    "Mark Price ($)": latest_close,
                    "Stop Loss ($)": open_pos["stop"],
                    "Take Profit ($)": open_pos["tp"] if open_pos["tp"] is not None else np.nan,
                    "Unrealized PnL ($)": unrealized,
                    "Unrealized Return (%)": pnl_pct,
                }
            ]
        )
        st.dataframe(
            pos_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Opened At": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
                "Shares": st.column_config.NumberColumn(format="%.4f"),
                "Position Value ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Entry Price ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Mark Price ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Stop Loss ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Take Profit ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Unrealized PnL ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Unrealized Return (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            },
        )

    tab_chart, tab_closed = st.tabs(["Live Chart & Signals", "Closed Positions"])
    with tab_chart:
        st.plotly_chart(price_chart(df_sig.tail(150), closed_df), width="stretch")

    with tab_closed:
        if closed_df.empty:
            st.info("No closed trades yet in this session.")
        else:
            disp_closed = closed_df.copy()
            disp_closed["Holding Time"] = disp_closed["Holding Time"].apply(
                lambda td: f"{td.days}d {td.seconds // 3600}h {(td.seconds % 3600) // 60}m"
            )
            st.dataframe(
                disp_closed,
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


if is_running:
    @st.fragment(run_every=int(poll_seconds))
    def _auto_live_panel():
        _render_live_dashboard()

    _auto_live_panel()
else:
    if refresh_clicked:
        st.toast("Market snapshot refreshed.")
    _render_live_dashboard()
