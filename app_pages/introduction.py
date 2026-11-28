import streamlit as st

st.title("📈 Trading Strategy Backtester & Live Simulator")
st.markdown(
    "A systematic trading workbench to **backtest**, **paper-trade live**, and "
    "**benchmark** technical strategies on Yahoo Finance market data."
)

st.divider()

st.subheader("Team")
members = ["Jason Nguyen", "Thi Quyen Vo", "Thanh Liem Huynh", "Vo Hoang Dang"]
cols = st.columns(len(members))
for col, mem in zip(cols, members):
    with col.container(border=True):
        st.markdown(
            f"<p style='text-align:center; margin:0; font-weight:600;'>{mem}</p>",
            unsafe_allow_html=True,
        )

st.divider()

st.subheader("Modules")
c1, c2, c3 = st.columns(3, gap="medium")

with c1.container(border=True):
    st.markdown("#### 📈 Backtest")
    st.write(
        "Test 12 long-only strategies on historical OHLCV bars with ATR sizing, "
        "Stop Loss, Take Profit, fees, and performance heatmaps."
    )
    st.page_link("app_pages/strat_display.py", label="Open Backtest", icon="📈")

with c2.container(border=True):
    st.markdown("#### ⚡ Live Simulation")
    st.write(
        "Run candle-driven paper trading on live Yahoo Finance bars and monitor "
        "account balance, open risk, and closed trades."
    )
    st.page_link("app_pages/live_sim.py", label="Open Live Simulation", icon="⚡")

with c3.container(border=True):
    st.markdown("#### 📊 Report")
    st.write(
        "Compare all 12 strategies against Buy & Hold with expectancy, fee drag, "
        "drawdown duration, and interactive chart toggles."
    )
    st.page_link("app_pages/compare.py", label="Open Report", icon="📊")
