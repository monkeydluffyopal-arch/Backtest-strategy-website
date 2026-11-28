"""Unit tests for backtest.py."""

import unittest

import numpy as np
import pandas as pd

from backtest import compute_metrics, format_duration, run_backtest


def _make_ohlcv(prices, start="2024-01-01", freq="1D", high_pad=2.0, low_pad=2.0):
    idx = pd.date_range(start=start, periods=len(prices), freq=freq)
    close = np.asarray(prices, dtype=float)
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + high_pad,
            "Low": close - low_pad,
            "Close": close,
            "Volume": 1000,
        },
        index=idx,
    )
    return df


class TestBacktestEngine(unittest.TestCase):
    def test_no_lookahead_executes_next_bar_open(self):
        # 20 bars so ATR(14) is valid by bar 15
        prices = [100.0] * 20
        df = _make_ohlcv(prices, high_pad=1.0, low_pad=1.0)
        df["Open"] = 100.0
        df.iloc[16, df.columns.get_loc("Open")] = 105.0  # bar 16 opens higher
        df["position"] = 0
        df.iloc[15, df.columns.get_loc("position")] = 1  # signal at bar 15 close
        df.iloc[16, df.columns.get_loc("position")] = 1
        df.iloc[17, df.columns.get_loc("position")] = 0  # exit signal at bar 17 close -> bar 18 open

        eq, trades = run_backtest(
            df, capital=10000.0, risk_pct=1.0, atr_mult=5.0, atr_len=14,
            take_profit_mult=0.0, fee_pct=0.0,
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0]["Entry date"], df.index[16])
        self.assertEqual(trades.iloc[0]["Entry price"], 105.0)
        self.assertEqual(trades.iloc[0]["Exit date"], df.index[18])
        self.assertEqual(trades.iloc[0]["Exit reason"], "Signal")
        self.assertFalse(eq.empty)

    def test_stop_loss_and_take_profit_with_cooldown(self):
        prices = [100.0] * 22
        df = _make_ohlcv(prices, high_pad=0.5, low_pad=0.5)
        df["position"] = 0
        # Always-on signal from bar 14 onward
        df.iloc[14:, df.columns.get_loc("position")] = 1
        # Bar 15 enters at Open=100; ATR(14) is ~1.0, stop_dist = 2*1 = 2 -> SL=98, TP=100 + 1.5*2 = 103
        # Bar 17 spikes above TP (104)
        df.iloc[17, df.columns.get_loc("High")] = 104.0

        _, trades = run_backtest(
            df, capital=10000.0, risk_pct=2.0, atr_mult=2.0, atr_len=14,
            take_profit_mult=1.5, fee_pct=0.0,
        )
        # Should exit on bar 17 at TP and NOT re-enter on bar 18 because signal never turned off
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0]["Exit reason"], "Take profit")
        self.assertAlmostEqual(trades.iloc[0]["Exit price"], 103.0, places=4)

    def test_conservative_sl_before_tp_same_bar(self):
        prices = [100.0] * 20
        df = _make_ohlcv(prices, high_pad=0.5, low_pad=0.5)
        df["position"] = 0
        df.iloc[14:18, df.columns.get_loc("position")] = 1
        # Bar 16 hits both SL (low=90) and TP (high=110)
        df.iloc[16, df.columns.get_loc("Low")] = 90.0
        df.iloc[16, df.columns.get_loc("High")] = 110.0

        _, trades = run_backtest(
            df, capital=10000.0, risk_pct=1.0, atr_mult=2.0, atr_len=14,
            take_profit_mult=1.5, fee_pct=0.0,
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades.iloc[0]["Exit reason"], "Stop loss")

    def test_fees_reduce_net_profit_and_metrics(self):
        prices = [100.0] * 20
        df = _make_ohlcv(prices, high_pad=0.5, low_pad=0.5)
        df["position"] = 0
        df.iloc[14:17, df.columns.get_loc("position")] = 1
        # Flat price (entry 100, exit 100) -> gross profit = 0, net profit = -fees
        eq, trades = run_backtest(
            df, capital=10000.0, risk_pct=1.0, atr_mult=2.0, atr_len=14,
            take_profit_mult=1.5, fee_pct=0.05,
        )
        m = compute_metrics(eq, trades, 10000.0)
        self.assertEqual(m["n_trades"], 1)
        self.assertAlmostEqual(m["gross_profit"], 0.0, places=6)
        self.assertGreater(m["total_fees"], 0.0)
        self.assertAlmostEqual(m["total_net_profit"], -m["total_fees"], places=6)
        self.assertAlmostEqual(m["expectancy"], -m["total_fees"], places=6)

    def test_zero_trades_metrics(self):
        df = _make_ohlcv([100.0] * 20)
        df["position"] = 0
        eq, trades = run_backtest(df, capital=10000.0, risk_pct=1.0, atr_mult=2.0)
        m = compute_metrics(eq, trades, 10000.0)
        self.assertEqual(m["n_trades"], 0)
        self.assertEqual(m["final_equity"], 10000.0)
        self.assertEqual(m["expectancy"], 0.0)
        self.assertEqual(m["total_fees"], 0.0)
        self.assertEqual(m["max_win_streak"], 0)
        self.assertEqual(m["max_loss_streak"], 0)

    def test_breakeven_win_rate_and_streaks(self):
        idx = pd.date_range("2024-01-01", periods=10, freq="1D")
        eq = pd.DataFrame(
            {
                "Strategy": [1000, 1050, 1020, 1010, 1060, 1100, 1080, 1090, 1120, 1150],
                "Buy & Hold": [1000] * 10,
                "Drawdown (%)": [0.0, 0.0, -2.85, -3.8, 0.0, 0.0, -1.8, -0.9, 0.0, 0.0],
            },
            index=idx,
        )
        trades = pd.DataFrame(
            {
                "Entry date": [idx[0], idx[2], idx[4], idx[6], idx[8]],
                "Exit date": [idx[1], idx[3], idx[5], idx[7], idx[9]],
                "Gross PnL ($)": [100.0, -100.0, 80.0, -100.0, 100.0],
                "Fees ($)": [2.0, 2.0, 2.0, 2.0, 2.0],
                "PnL ($)": [98.0, -102.0, 78.0, -102.0, 98.0],
                "Holding Time": [pd.Timedelta(days=1)] * 5,
            }
        )
        m = compute_metrics(eq, trades, 1000.0)
        self.assertEqual(m["max_win_streak"], 1)
        self.assertEqual(m["max_loss_streak"], 1)
        self.assertEqual(m["max_underwater_days"], 3.0)
        self.assertEqual(m["avg_holding_str"], "1d")
        expected_rr = ((98 + 78 + 98) / 3.0) / 102.0
        self.assertAlmostEqual(m["rr"], expected_rr, places=6)
        self.assertAlmostEqual(m["breakeven_win_rate"], 100.0 / (1.0 + expected_rr), places=6)
        self.assertEqual(format_duration(pd.Timedelta(hours=27)), "1d 3h")


if __name__ == "__main__":
    unittest.main()
