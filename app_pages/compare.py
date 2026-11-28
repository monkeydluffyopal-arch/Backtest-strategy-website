"""
compare.py (Report Page)
------------------------
Benchmarks all 12 built-in strategies against pure Buy & Hold (0% fee)
on the Backtest dataset and risk configuration.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtest import compute_metrics, run_backtest
from charts import BENCH_COLOR, STRATEGY_COLOR
from strategies import DEFAULT_PARAMS, STRATEGIES

BACKTEST_PAGE = "app_pages/strat_display.py"

st.title("📊 Strategy Performance Report")
st.caption("12 strategies benchmarked against Buy & Hold on the same data and risk settings.")

bt = st.session_state.get("backtest")
if bt is None:
    st.info("Run a backtest first to generate the comparison report.", icon="ℹ️")
    st.page_link(BACKTEST_PAGE, label="Go to Backtest", icon="📈")
    st.stop()

base = bt["strat"]
base_label = f"{base} (selected)"
data = bt["data"]
tp_mult = bt.get("tp_mult", 1.5)
fee_pct = bt.get("fee_pct", 0.05)

params_text = ", ".join(f"{k}={v}" for k, v in bt["params"].items())
with st.container(border=True):
    st.markdown(
        f"**Ticker:** {bt['tick']} &nbsp;|&nbsp; "
        f"**Period:** {bt['start_date']} → {bt['end_date']} &nbsp;|&nbsp; "
        f"**Interval:** {bt['interval']}  \n"
        f"**Selected:** {base} ({params_text})  \n"
        f"**Capital:** ${bt['capital']:,.2f} &nbsp;|&nbsp; "
        f"**Risk:** {bt['risk_pct']}% &nbsp;|&nbsp; "
        f"**SL:** {bt['atr_mult']}×ATR({bt['atr_len']}) &nbsp;|&nbsp; "
        f"**TP:** {tp_mult}×SL &nbsp;|&nbsp; "
        f"**Fee:** {fee_pct:.2f}% / side"
    )

with st.sidebar:
    st.header("Report Settings")
    rank_by = st.selectbox(
        "Rank strategies by",
        [
            "Expectancy ($)",
            "Total Net Profit ($)",
            "Sharpe Ratio",
            "Total Return (%)",
            "Max Drawdown (%)",
            "Win Rate (%)",
        ],
    )
    st.divider()
    st.subheader("Show / Hide Strategies")
    show_bh = st.checkbox("Buy & Hold (0% fee benchmark)", value=True, key="rep_bh")

    all_labels = [base_label] + [s for s in STRATEGIES if s != base]
    c_all, c_none = st.columns(2)
    if c_all.button("Select All", width="stretch"):
        for lbl in all_labels:
            st.session_state[f"vis_{lbl}"] = True
    if c_none.button("Only Selected", width="stretch"):
        for lbl in all_labels:
            st.session_state[f"vis_{lbl}"] = lbl == base_label

    visible_labels = []
    for lbl in all_labels:
        if st.checkbox(lbl, value=True, key=f"vis_{lbl}"):
            visible_labels.append(lbl)


def _run_one(name: str, params: dict):
    _, signal_fn, min_bars_fn = STRATEGIES[name]
    if len(data) < min_bars_fn(params):
        return None, None, f"needs at least {min_bars_fn(params)} bars"
    result = signal_fn(data, **params)
    eq, trades = run_backtest(
        result,
        capital=bt["capital"],
        risk_pct=bt["risk_pct"],
        atr_mult=bt["atr_mult"],
        atr_len=bt["atr_len"],
        take_profit_mult=tp_mult,
        fee_pct=fee_pct,
    )
    return eq, compute_metrics(eq, trades, bt["capital"]), None


runs = [(base_label, base, bt["params"])] + [
    (name, name, DEFAULT_PARAMS[name]) for name in STRATEGIES if name != base
]

rows, curves, skipped = [], {}, []
progress = st.progress(0.0, text="Evaluating strategies...")
for i, (label, name, params) in enumerate(runs):
    try:
        eq, m, reason = _run_one(name, params)
    except Exception as err:
        eq, m, reason = None, None, str(err)

    if eq is None:
        skipped.append(f"{label}: {reason}")
    else:
        curves[label] = eq
        rows.append(
            {
                "Strategy": label,
                "Final Equity ($)": m["final_equity"],
                "Total Net Profit ($)": m["total_net_profit"],
                "Gross Profit ($)": m["gross_profit"],
                "Total Paid Fees ($)": m["total_fees"],
                "Expectancy ($)": m["expectancy"],
                "Total Return (%)": m["total_return"],
                "vs. B&H (%)": m["total_return"] - m["benchmark"],
                "Sharpe Ratio": m["sharpe"],
                "Max Drawdown (%)": m["max_dd"],
                "Max Underwater": m["max_underwater_str"],
                "Win Rate (%)": m["win_rate"],
                "Break-even WR (%)": m["breakeven_win_rate"],
                "Avg Win / Loss": m["rr"],
                "Win/Loss Streak": f"{m['max_win_streak']}W / {m['max_loss_streak']}L",
                "Avg. Hold Time": m["avg_holding_str"],
                "Trades": m["n_trades"],
            }
        )
    progress.progress((i + 1) / len(runs), text=f"Evaluating {label}...")
progress.empty()

if skipped:
    st.warning("Skipped strategies:  \n- " + "  \n- ".join(skipped))

if not rows:
    st.error("No strategies could be evaluated on this dataset.")
    st.stop()

table = pd.DataFrame(rows).sort_values(rank_by, ascending=False).reset_index(drop=True)
table.insert(0, "Rank", range(1, len(table) + 1))

any_label = next(iter(curves))
bh_final = float(curves[any_label]["Buy & Hold"].iloc[-1])
bh_return = (bh_final / bt["capital"] - 1.0) * 100.0

best = table.iloc[0]
best_ret = table.loc[table["Total Return (%)"].idxmax()]
safest = table.loc[table["Max Drawdown (%)"].idxmax()]

h1 = st.columns(4, gap="small")
h1[0].metric(
    f"Top ({rank_by})",
    best["Strategy"].replace(" (selected)", ""),
    f"{best[rank_by]:,.2f}",
    delta_color="off",
    border=True,
)
h1[1].metric(
    "Highest Return",
    best_ret["Strategy"].replace(" (selected)", ""),
    f"{best_ret['Total Return (%)']:+.2f}%",
    border=True,
)
h1[2].metric(
    "Smallest Drawdown",
    safest["Strategy"].replace(" (selected)", ""),
    f"{safest['Max Drawdown (%)']:.2f}%",
    delta_color="off",
    border=True,
)
h1[3].metric(
    "Buy & Hold (0% fee)",
    f"${bh_final:,.2f}",
    f"{bh_return:+.2f}%",
    border=True,
)

filtered_table = table[table["Strategy"].isin(visible_labels)]

tab1, tab2, tab3 = st.tabs(["Performance Table", "Equity Curves", "Risk vs. Return"])

with tab1:
    st.dataframe(
        filtered_table,
        width="stretch",
        hide_index=True,
        column_config={
            "Final Equity ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Total Net Profit ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Gross Profit ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Total Paid Fees ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Expectancy ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Total Return (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "vs. B&H (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Sharpe Ratio": st.column_config.NumberColumn(format="%.2f"),
            "Max Drawdown (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Win Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Break-even WR (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Avg Win / Loss": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.download_button(
        "⬇️ Download Report (CSV)",
        table.to_csv(index=False).encode("utf-8"),
        file_name=f"{bt['tick']}_strategy_report.csv",
        mime="text/csv",
    )

with tab2:
    if not visible_labels and not show_bh:
        st.info("Enable at least one strategy or Buy & Hold in the sidebar.")
    else:
        fig = go.Figure()
        for label in visible_labels:
            if label not in curves:
                continue
            eq = curves[label]
            is_base = label == base_label
            fig.add_trace(
                go.Scatter(
                    x=eq.index,
                    y=eq["Strategy"],
                    name=label,
                    mode="lines",
                    line=dict(
                        width=3 if is_base else 1.5,
                        color=STRATEGY_COLOR if is_base else None,
                    ),
                    opacity=1.0 if is_base else 0.8,
                )
            )
        if show_bh:
            fig.add_trace(
                go.Scatter(
                    x=curves[any_label].index,
                    y=curves[any_label]["Buy & Hold"],
                    name="Buy & Hold (0% fee)",
                    mode="lines",
                    line=dict(color=BENCH_COLOR, width=2.0, dash="dot"),
                )
            )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=560,
            yaxis_title="Equity ($)",
            hovermode="x unified",
            margin=dict(l=60, r=20, t=40, b=20),
            legend=dict(orientation="h", y=-0.18),
        )
        st.plotly_chart(fig, width="stretch")

with tab3:
    if filtered_table.empty:
        st.info("Enable at least one strategy in the sidebar to view Risk vs. Return.")
    else:
        st.caption("Top-right is ideal: higher net return with smaller maximum drawdown.")
        fig = go.Figure()
        for _, row in filtered_table.iterrows():
            is_base = row["Strategy"] == base_label
            fig.add_trace(
                go.Scatter(
                    x=[row["Max Drawdown (%)"]],
                    y=[row["Total Return (%)"]],
                    mode="markers+text",
                    name=row["Strategy"],
                    text=[row["Strategy"].replace(" (selected)", " ★")],
                    textposition="top center",
                    marker=dict(
                        size=16 if is_base else 11,
                        color=STRATEGY_COLOR if is_base else "#90A4AE",
                        line=dict(width=1, color="#0E1117"),
                    ),
                    hovertemplate=(
                        f"<b>{row['Strategy']}</b><br>"
                        f"Return: %{{y:.2f}}%<br>"
                        f"Max Drawdown: %{{x:.2f}}%<br>"
                        f"Expectancy: ${row['Expectancy ($)']:,.2f}<br>"
                        f"Sharpe: {row['Sharpe Ratio']:.2f}<extra></extra>"
                    ),
                )
            )
        if show_bh:
            fig.add_hline(
                y=bh_return,
                line_dash="dot",
                line_color=BENCH_COLOR,
                annotation_text=f"Buy & Hold ({bh_return:+.2f}%)",
                annotation_position="bottom right",
            )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=550,
            showlegend=False,
            xaxis_title="Max Drawdown (%)",
            yaxis_title="Total Return (%)",
            margin=dict(l=60, r=20, t=40, b=20),
        )
        st.plotly_chart(fig, width="stretch")
