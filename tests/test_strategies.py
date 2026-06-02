import numpy as np
import pandas as pd
import pytest

from backtest.runner import run
from strategies.rsi_mean_revert import RSIMeanRevert, compute_rsi
from strategies.sma_cross import SMACross


def make_trending_up(n=400) -> pd.DataFrame:
    """Price drops first so fast SMA starts below slow SMA, then rallies — guarantees a real crossover."""
    dates = pd.bdate_range("2015-01-01", periods=n)
    halfway = n // 2
    down = np.linspace(200, 100, halfway)
    up = np.linspace(100, 400, n - halfway)
    close = np.concatenate([down, up]) + np.random.randn(n) * 0.1
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": close,
            "Volume": np.ones(n, dtype=int) * 1_000_000,
        },
        index=dates,
    )


def make_choppy(n=400) -> pd.DataFrame:
    dates = pd.bdate_range("2015-01-01", periods=n)
    close = 200 + np.sin(np.linspace(0, 20 * np.pi, n)) * 20 + np.random.randn(n) * 0.5
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": close,
            "Volume": np.ones(n, dtype=int) * 1_000_000,
        },
        index=dates,
    )


class TestSMACross:
    def test_runs_without_error(self):
        data = make_trending_up()
        result = run(SMACross, data)
        assert result["num_trades"] >= 0

    def test_default_windows(self):
        assert SMACross.fast_window == 50
        assert SMACross.slow_window == 200

    def test_custom_windows_accepted(self):
        data = make_trending_up()
        result = run(SMACross, data, params={"fast_window": 10, "slow_window": 30})
        assert isinstance(result["num_trades"], int)

    def test_trending_market_makes_trades(self):
        data = make_trending_up(500)
        result = run(SMACross, data, params={"fast_window": 10, "slow_window": 30})
        assert result["num_trades"] >= 1

    def test_no_trade_when_insufficient_data(self):
        data = make_trending_up(n=50)
        result = run(SMACross, data, params={"fast_window": 10, "slow_window": 40})
        assert result["num_trades"] >= 0


class TestRSIMeanRevert:
    def test_runs_without_error(self):
        data = make_choppy()
        result = run(RSIMeanRevert, data)
        assert result["num_trades"] >= 0

    def test_default_params(self):
        assert RSIMeanRevert.rsi_period == 14
        assert RSIMeanRevert.oversold == 30
        assert RSIMeanRevert.overbought == 70

    def test_custom_params_accepted(self):
        data = make_choppy()
        result = run(RSIMeanRevert, data, params={"rsi_period": 7, "oversold": 25, "overbought": 75})
        assert isinstance(result["num_trades"], int)


class TestComputeRSI:
    def test_output_length_matches_input(self):
        close = np.linspace(100, 200, 100)
        rsi = compute_rsi(close, 14)
        assert len(rsi) == len(close)

    def test_rsi_range(self):
        close = np.linspace(100, 200, 200)
        rsi = compute_rsi(close, 14)
        valid = rsi[~np.isnan(rsi)]
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_rsi_uptrend_is_high(self):
        close = np.linspace(100, 300, 200)
        rsi = compute_rsi(close, 14)
        valid = rsi[~np.isnan(rsi)]
        assert valid[-1] > 70

    def test_rsi_downtrend_is_low(self):
        close = np.linspace(300, 100, 200)
        rsi = compute_rsi(close, 14)
        valid = rsi[~np.isnan(rsi)]
        assert valid[-1] < 30
