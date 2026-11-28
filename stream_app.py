import streamlit as st

st.set_page_config(
    page_title="Trading Strategy Backtester & Live Simulator",
    page_icon="📈",
    layout="wide",
)

page = st.navigation(
    [
        st.Page("app_pages/introduction.py", title="Introduction", icon="🏠"),
        st.Page("app_pages/strat_display.py", title="Backtest", icon="📈"),
        st.Page("app_pages/live_sim.py", title="Live Simulation", icon="⚡"),
        st.Page("app_pages/compare.py", title="Report", icon="📊"),
    ]
)

page.run()
