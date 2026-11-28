"""
charts.py
---------
Plotly visualizations (Dark theme) shared across Backtest, Live Simulation, and Report.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_loader import INTRADAY_INTERVALS

STRATEGY_COLOR = "#1ABC9C"
BENCH_COLOR = "#6C7BF2"
DD_COLOR = "#E74C3C"
PROFIT_COLOR = "#27AE60"

OVERLAYS = [
    "SMA_fast", "SMA_slow", "SMA_trend",
    "BB_lower", "BB_mid", "BB_upper",
    "DC_lower", "DC_upper",
    "KC_lower", "KC_mid", "KC_upper",
    "SUPERTREND", "ATR_upper", "ATR_lower",
]
OSCILLATORS = [
    "RSI", "MACD", "MACD_signal", "MACD_hist",
    "ROC", "ZSCORE", "STOCH_k", "STOCH_d",
]

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _apply_dark_layout(fig: go.Figure, **kwargs) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        **kwargs,
    )
    return fig


def price_chart(df: pd.DataFrame, trades: pd.DataFrame) -> go.Figure:
    """Candlestick chart with indicator overlays, entry/exit markers, and oscillator panel."""
    overlays = [col for col in OVERLAYS if col in df.columns]
    oscillators = [col for col in OSCILLATORS if col in df.columns]
    rows = 2 if oscillators else 1

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28] if rows == 2 else [1.0],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color="#26A69A",
            decreasing_line_color="#EF5350",
        ),
        row=1,
        col=1,
    )

    for col in overlays:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                name=col,
                mode="lines",
                line=dict(width=1.3),
            ),
            row=1,
            col=1,
        )

    if trades is not None and not trades.empty:
        fig.add_trace(
            go.Scatter(
                x=trades["Entry date"],
                y=trades["Entry price"],
                mode="markers",
                name="Buy",
                marker=dict(
                    symbol="triangle-up",
                    size=11,
                    color="#00E676",
                    line=dict(width=1, color="#0E1117"),
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=trades["Exit date"],
                y=trades["Exit price"],
                mode="markers",
                name="Sell",
                marker=dict(
                    symbol="triangle-down",
                    size=11,
                    color=DD_COLOR,
                    line=dict(width=1, color="#0E1117"),
                ),
                customdata=trades["Exit reason"],
                hovertemplate="Sell: %{y:.2f}<br>%{customdata}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    for col in oscillators:
        if col == "MACD_hist":
            fig.add_trace(
                go.Bar(x=df.index, y=df[col], name=col, marker_color="#78909C"),
                row=2,
                col=1,
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df[col], name=col, mode="lines", line=dict(width=1.2)
                ),
                row=2,
                col=1,
            )

    return _apply_dark_layout(
        fig,
        height=650 if rows == 2 else 520,
        xaxis_rangeslider_visible=False,
        margin=dict(l=55, r=20, t=40, b=20),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.04, x=0),
    )


def equity_chart(eq: pd.DataFrame) -> go.Figure:
    """Equity curve (Strategy vs Buy & Hold) and underwater drawdown panel."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.7, 0.3],
    )
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq["Strategy"],
            name="Strategy ($)",
            line=dict(color=STRATEGY_COLOR, width=2.2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq["Buy & Hold"],
            name="Buy & Hold ($)",
            line=dict(color=BENCH_COLOR, width=1.6, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq["Drawdown (%)"],
            name="Drawdown (%)",
            fill="tozeroy",
            line=dict(color=DD_COLOR, width=1),
            fillcolor="rgba(231, 76, 60, 0.35)",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    return _apply_dark_layout(
        fig,
        height=580,
        margin=dict(l=55, r=20, t=40, b=20),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.03, x=0),
    )


def monthly_return_heatmap(eq: pd.DataFrame) -> go.Figure | None:
    """Monthly return (%) heatmap with months (1-12) on Y-axis and years on X-axis."""
    if eq.empty or len(eq) < 2:
        return None

    monthly_end = eq["Strategy"].resample("ME").last().dropna()
    if monthly_end.empty:
        return None

    # Compute return for each month relative to prior month end (or initial equity for first month)
    prev_vals = monthly_end.shift(1)
    prev_vals.iloc[0] = eq["Strategy"].iloc[0]
    monthly_ret = (monthly_end / prev_vals - 1.0) * 100.0

    df_m = pd.DataFrame(
        {
            "Year": monthly_ret.index.year,
            "Month": monthly_ret.index.month,
            "Return": monthly_ret.values,
        }
    )
    pivot = df_m.pivot(index="Month", columns="Year", values="Return").reindex(range(1, 13))
    years = [str(y) for y in pivot.columns]
    z = pivot.to_numpy(dtype=float)

    text = np.empty(z.shape, dtype=object)
    for r in range(z.shape[0]):
        for c in range(z.shape[1]):
            val = z[r, c]
            text[r, c] = f"{val:+.2f}%" if np.isfinite(val) else ""

    max_abs = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    max_abs = max(max_abs, 0.5)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=years,
            y=MONTH_NAMES,
            zmin=-max_abs,
            zmid=0.0,
            zmax=max_abs,
            colorscale=[
                [0.0, "#C0392B"],
                [0.45, "#641E16"],
                [0.5, "#1E2430"],
                [0.55, "#145A32"],
                [1.0, "#27AE60"],
            ],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=11, color="#FAFAFA"),
            hovertemplate="Year %{x} | %{y}<br>Return: %{text}<extra></extra>",
            colorbar=dict(title="Return %"),
            xgap=3,
            ygap=3,
        )
    )
    fig.update_yaxes(autorange="reversed", title_text="Month")
    fig.update_xaxes(type="category", title_text="Year")
    return _apply_dark_layout(
        fig,
        title="Monthly Return Heatmap (%)",
        height=460,
        margin=dict(l=60, r=20, t=50, b=40),
    )


def entry_timing_heatmap(
    trades: pd.DataFrame, df: pd.DataFrame, interval: str
) -> go.Figure | None:
    """Entry frequency heatmap (Time of day in Toronto TZ vs Weekday Mon-Sun)."""
    if interval not in INTRADAY_INTERVALS or trades.empty:
        return None

    entries = pd.to_datetime(trades["Entry date"])
    entry_df = pd.DataFrame(
        {
            "Weekday": entries.dt.dayofweek,  # 0=Mon .. 6=Sun
            "Time": entries.dt.strftime("%H:%M"),
        }
    )

    # Include all time-of-day slots observed in the downloaded dataset for full session context
    all_times = sorted(pd.to_datetime(df.index).strftime("%H:%M").unique())
    counts = entry_df.groupby(["Time", "Weekday"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=all_times, columns=range(7), fill_value=0)

    z = counts.to_numpy(dtype=int)
    text = np.where(z > 0, z.astype(str), "")

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=WEEKDAY_NAMES,
            y=counts.index.tolist(),
            colorscale=[
                [0.0, "#161B22"],
                [0.01, "#0E4D45"],
                [1.0, "#1ABC9C"],
            ],
            zmin=0,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=11, color="#FAFAFA"),
            hovertemplate="Day: %{x}<br>Time (Toronto): %{y}<br>Entries: %{z}<extra></extra>",
            colorbar=dict(title="Entries"),
            xgap=2,
            ygap=2,
        )
    )
    fig.update_yaxes(autorange="reversed", type="category", title_text="Time of Day (America/Toronto)")
    fig.update_xaxes(type="category", title_text="Weekday")
    return _apply_dark_layout(
        fig,
        title=f"Entry Timing Heatmap — Toronto Time ({interval})",
        height=max(420, min(780, 18 * len(all_times) + 120)),
        margin=dict(l=80, r=20, t=50, b=40),
    )
