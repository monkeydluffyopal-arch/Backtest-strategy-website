"""
data_loader.py
--------------
Shared Yahoo Finance data fetching, interval constraints, timezone normalization
(America/Toronto for intraday data), and friendly error handling.
"""

from datetime import date, timedelta

import pandas as pd
import streamlit as st
import yfinance as yf

DEFAULT_TICKERS = ["SPY", "QQQ", "BTC-USD", "AAPL", "NVDA", "MSFT", "TSLA", "ETH-USD"]

# Max lookback days supported by Yahoo Finance per interval (None = full history)
MAX_DAYS = {
    "1m": 7,
    "2m": 59,
    "5m": 59,
    "15m": 59,
    "30m": 59,
    "60m": 729,
    "90m": 59,
    "1h": 729,
    "1d": None,
    "5d": None,
    "1wk": None,
    "1mo": None,
    "3mo": None,
}

# Period strings used when fetching live simulation history
LIVE_PERIOD = {
    "1m": "7d",
    "2m": "60d",
    "5m": "60d",
    "15m": "60d",
    "30m": "60d",
    "60m": "730d",
    "90m": "60d",
    "1h": "730d",
    "1d": "2y",
    "5d": "5y",
    "1wk": "10y",
    "1mo": "max",
    "3mo": "max",
}

INTRADAY_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
TORONTO_TZ = "America/Toronto"


def _normalize_ohlcv(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in required):
        return pd.DataFrame()
    out = df[required].copy()
    idx = pd.to_datetime(out.index)
    if interval in INTRADAY_INTERVALS:
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        idx = idx.tz_convert(TORONTO_TZ).tz_localize(None)
    else:
        if idx.tz is not None:
            idx = idx.tz_localize(None)
    out.index = idx.as_unit("ns")
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def validate_inputs(
    ticker: str | None,
    interval: str | None,
    strat: str | None,
    params: dict,
    start_date: date | None = None,
    end_date: date | None = None,
    today: date | None = None,
) -> list[str]:
    """Return a list of validation error messages before hitting yfinance."""
    errors = []
    today = today or date.today()

    if not ticker or not str(ticker).strip():
        errors.append("Please select or enter a valid Yahoo Finance ticker.")
    if not interval:
        errors.append("Please select an interval.")
    elif interval not in MAX_DAYS:
        errors.append(f"Interval '{interval}' is not supported by Yahoo Finance.")
    if not strat:
        errors.append("Please select a strategy.")

    if start_date is not None and end_date is not None:
        if interval in INTRADAY_INTERVALS:
            if start_date > end_date:
                errors.append("Start date cannot be after end date.")
        elif start_date >= end_date:
            errors.append("Start date must be before end date.")
        if end_date > today:
            errors.append("End date cannot be in the future.")
        if interval in MAX_DAYS and MAX_DAYS[interval] is not None:
            limit = MAX_DAYS[interval]
            earliest = today - timedelta(days=limit)
            if start_date < earliest:
                errors.append(
                    f"Interval `{interval}` only keeps the last {limit} days on Yahoo Finance "
                    f"(on or after {earliest})."
                )

    if strat == "SMA Crossover" and params.get("fast", 0) >= params.get("slow", 0):
        errors.append("Fast SMA must be shorter than Slow SMA.")
    if strat == "MACD Crossover" and params.get("fast", 0) >= params.get("slow", 0):
        errors.append("MACD Fast period must be shorter than Slow period.")
    if strat == "RSI Reversal" and params.get("low", 0) >= params.get("high", 100):
        errors.append("RSI Oversold threshold must be below Overbought threshold.")
    if strat == "Stochastic" and params.get("low", 0) >= params.get("high", 100):
        errors.append("Stochastic Oversold threshold must be below Overbought threshold.")
    if strat == "SMA200 + RSI" and params.get("buy", 0) >= params.get("sell", 100):
        errors.append("Buy RSI threshold must be below Sell RSI threshold.")

    return errors


@st.cache_data(ttl="5h", show_spinner=False)
def _cached_history(ticker: str, start_date: date, end_date: date, interval: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(
        start=start_date,
        end=end_date + timedelta(days=1),
        interval=interval,
        auto_adjust=True,
    )
    return _normalize_ohlcv(df, interval)


def load_historical_data(
    ticker: str, start_date: date, end_date: date, interval: str
) -> tuple[pd.DataFrame, str | None]:
    """Fetch historical OHLCV data with friendly rate-limit and ticker error handling."""
    try:
        df = _cached_history(ticker, start_date, end_date, interval)
    except Exception as exc:
        msg = str(exc)
        if "RateLimit" in type(exc).__name__ or "Too Many Requests" in msg or "429" in msg:
            return pd.DataFrame(), (
                "Yahoo Finance rate limit reached. Please wait a moment and try again."
            )
        return pd.DataFrame(), f"Failed to fetch data for {ticker}: {msg}"

    if df.empty:
        return df, (
            f"No data returned for '{ticker}' ({interval}, {start_date} → {end_date}). "
            "Check that the symbol is supported by Yahoo Finance and the range is valid."
        )
    return df, None


def load_live_data(ticker: str, interval: str) -> tuple[pd.DataFrame, str | None]:
    """Fetch recent OHLCV candles for live paper trading (short cache for responsiveness)."""
    period = LIVE_PERIOD.get(interval, "60d")
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
        out = _normalize_ohlcv(df, interval)
    except Exception as exc:
        msg = str(exc)
        if "RateLimit" in type(exc).__name__ or "Too Many Requests" in msg or "429" in msg:
            return pd.DataFrame(), (
                "Yahoo Finance rate limit reached during live refresh. "
                "Please wait a few seconds before polling again."
            )
        return pd.DataFrame(), f"Failed to fetch live data for {ticker}: {msg}"

    if out.empty:
        return out, (
            f"No live data found for '{ticker}' at interval '{interval}'. "
            "Verify the ticker symbol is valid on Yahoo Finance."
        )
    return out, None
