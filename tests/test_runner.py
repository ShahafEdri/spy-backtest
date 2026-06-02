import numpy as np
import pandas as pd
import pytest

from backtest.runner import run
from strategies.sma_cross import SMACross


def make_synthetic_data(n=500) -> pd.DataFrame:
    dates = pd.bdate_range("2015-01-01", periods=n)
    close = 200 + np.cumsum(np.random.randn(n) * 0.5)
    close = np.abs(close) + 10
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Close": close,
            "Volume": np.random.randint(1_000_000, 5_000_000, n),
        },
        index=dates,
    )


def test_run_returns_dict():
    data = make_synthetic_data()
    result = run(SMACross, data)
    assert isinstance(result, dict)


def test_required_keys():
    data = make_synthetic_data()
    result = run(SMACross, data)
    required = {
        "total_return_pct",
        "cagr_pct",
        "sharpe",
        "max_drawdown_pct",
        "win_rate_pct",
        "num_trades",
        "buy_hold_return_pct",
        "equity_curve",
        "trades",
    }
    assert required.issubset(result.keys())


def test_numeric_metrics_are_floats():
    data = make_synthetic_data()
    result = run(SMACross, data)
    for key in ("total_return_pct", "cagr_pct", "sharpe", "max_drawdown_pct", "win_rate_pct", "buy_hold_return_pct"):
        assert isinstance(result[key], float), f"{key} should be float"


def test_num_trades_is_int():
    data = make_synthetic_data()
    result = run(SMACross, data)
    assert isinstance(result["num_trades"], int)


def test_equity_curve_is_series():
    data = make_synthetic_data()
    result = run(SMACross, data)
    assert isinstance(result["equity_curve"], pd.Series)


def test_trades_is_dataframe():
    data = make_synthetic_data()
    result = run(SMACross, data)
    assert isinstance(result["trades"], pd.DataFrame)


def test_buy_hold_calculation():
    data = make_synthetic_data(300)
    result = run(SMACross, data)
    expected_bh = (data["Close"].iloc[-1] / data["Close"].iloc[0] - 1) * 100
    assert abs(result["buy_hold_return_pct"] - expected_bh) < 0.01


def test_custom_params():
    data = make_synthetic_data()
    result = run(SMACross, data, params={"fast_window": 20, "slow_window": 100})
    assert isinstance(result, dict)
    assert "total_return_pct" in result
